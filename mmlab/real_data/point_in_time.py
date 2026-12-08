"""Disponibilité horodatée (point-in-time), séries révisées et univers (biais de survie).

Une donnée n'est utilisable pour une décision que si elle était CONNUE au moment de cette décision :
  * une barre quotidienne n'est connue qu'après la clôture de la séance ET le délai de publication du fournisseur ;
  * une série révisée (macro, fondamentaux) a plusieurs MILLÉSIMES : à la date t, on ne voit que la dernière valeur publiée avant t ;
  * un prix « ajusté » aujourd'hui des dividendes et fractionnements n'est pas le prix tel qu'il était connu à l'époque : les
    RENDEMENTS ajustés restent corrects, pas les NIVEAUX de prix passés ;
  * un univers limité aux actifs encore cotés aujourd'hui est biaisé vers le haut (biais de survie).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data import Dataset, data_fingerprint


@dataclass(frozen=True)
class AvailabilityRule:
    """Instant (UTC) où une barre devient connue : jour de la barre + heure de clôture (ou fin de journée) + latence de publication."""

    session_close: str | None = "21:00"  # HH:MM UTC de la clôture dans la journée de la barre ; None : la barre couvre 24 h (fin = jour suivant 00:00)
    latency: str = "30min"
    description: str = ""


DEFAULT_RULES = {
    "equity": AvailabilityRule("21:00", "30min", "séance américaine ≈ 21:00 UTC + 30 min de publication (À ADAPTER à la place et au fournisseur)"),
    "etf": AvailabilityRule("21:00", "30min", "idem actions"),
    "fx": AvailabilityRule("22:00", "15min", "clôture quotidienne de convention ≈ 22:00 UTC + 15 min"),
    "crypto": AvailabilityRule(None, "5min", "barre de 24 h UTC : connue au minuit suivant + 5 min"),
    "crypto4h": AvailabilityRule(None, "5min", "barre de 4 h UTC : connue à sa fin + 5 min"),
    "futures": AvailabilityRule("21:00", "60min", "règlement ≈ 21:00 UTC + 60 min"),
}


def availability(index: pd.DatetimeIndex, rule: AvailabilityRule, bar_hours: float = 24.0) -> pd.DatetimeIndex:
    """Instant à partir duquel chaque barre (horodatée à son ouverture UTC) est connue."""
    base = index.floor("D")
    if rule.session_close is None and bar_hours < 20:
        close = index + pd.Timedelta(hours=bar_hours)  # barre intrajournalière : connue à sa fin
    elif rule.session_close is None:
        close = base + pd.Timedelta(days=1)
    else:
        hh, mm = (int(x) for x in rule.session_close.split(":"))
        close = base + pd.Timedelta(hours=hh, minutes=mm)
    return close + pd.Timedelta(rule.latency)


def as_of_dataset(ds: Dataset, t, rule: AvailabilityRule | None = None) -> Dataset:
    """Le jeu de données TEL QU'IL ÉTAIT CONNU à l'instant `t` : seules les barres déjà publiées sont conservées."""
    rule = rule or DEFAULT_RULES.get(ds.market.name, DEFAULT_RULES["equity"])
    t = pd.Timestamp(t)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    keep = np.asarray(availability(ds.bars.index, rule, float(getattr(ds.market, "bar_hours", 24.0))) <= t)
    bars = ds.bars[keep]
    return dataclasses.replace(ds, bars=bars, data_hash=data_fingerprint(bars))


@dataclass
class VintageSeries:
    """Série révisée : chaque observation peut avoir plusieurs valeurs publiées à des dates différentes (millésimes)."""

    name: str
    rows: list = field(default_factory=list)  # (date d'observation, instant de publication, valeur)

    def add(self, obs_date, release_time, value: float) -> None:
        self.rows.append((pd.Timestamp(obs_date), pd.Timestamp(release_time), float(value)))

    def _frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["obs", "release", "value"]).sort_values(["obs", "release"])

    def as_of(self, t) -> pd.Series:
        """Dernière valeur publiée AVANT `t` pour chaque observation ; les observations non encore publiées sont absentes."""
        f = self._frame()
        f = f[f["release"] <= pd.Timestamp(t)]
        return f.groupby("obs")["value"].last()

    def first_release(self) -> pd.Series:
        f = self._frame()
        return f.groupby("obs")["value"].first()

    def latest(self) -> pd.Series:
        f = self._frame()
        return f.groupby("obs")["value"].last()

    def revision_report(self) -> dict:
        f = self._frame()
        g = f.groupby("obs")["value"]
        n_rev = int((g.count() > 1).sum())
        d = (g.last() - g.first()).abs()
        return {"n_observations": int(g.ngroups), "n_revised": n_rev, "share_revised": float(n_rev / max(g.ngroups, 1)),
                "mean_abs_revision": float(d.mean()) if len(d) else 0.0, "max_abs_revision": float(d.max()) if len(d) else 0.0}


@dataclass
class UniverseMember:
    symbol: str
    added: str  # date d'entrée dans l'univers (ex. d'indice)
    removed: str | None = None  # date de sortie (radiation de la cote, fusion, suspension...), None : toujours présent
    reason: str | None = None  # delisting | merger | suspension | index_removal
    terminal_return: float | None = None  # rendement jusqu'à la sortie ; DOIT être connu pour ne pas ignorer les faillites


@dataclass
class Universe:
    """Composition historique d'un univers : qui était dans l'univers à chaque date, y compris les actifs disparus."""

    name: str
    members: list = field(default_factory=list)

    def active(self, t) -> list[str]:
        t = pd.Timestamp(t)
        out = []
        for m in self.members:
            if pd.Timestamp(m.added) <= t and (m.removed is None or t < pd.Timestamp(m.removed)):
                out.append(m.symbol)
        return out

    def survivorship_report(self, datasets: dict, tolerance_bars: int = 5) -> dict:
        """Contrôle du biais de survie : données manquantes pour des membres, séries arrêtées sans sortie enregistrée, sorties sans rendement terminal."""
        listed = {m.symbol for m in self.members}
        have = set(datasets)
        end_global = max((pd.Timestamp(d.bars.index[-1]) for d in datasets.values()), default=None)
        ended_early, no_terminal, never_removed_but_stopped = [], [], []
        for m in self.members:
            d = datasets.get(m.symbol)
            if m.removed is not None and m.terminal_return is None:
                no_terminal.append(m.symbol)
            if d is not None and end_global is not None and m.removed is None:
                gap = (end_global - pd.Timestamp(d.bars.index[-1])).days
                if gap > tolerance_bars:
                    never_removed_but_stopped.append({"symbol": m.symbol, "ended": str(pd.Timestamp(d.bars.index[-1]).date()), "gap_days": int(gap)})
        removed = [m.symbol for m in self.members if m.removed is not None]
        missing = sorted(listed - have)
        removed_missing = sorted(set(removed) & set(missing))
        risk = "ÉLEVÉ" if (removed_missing or never_removed_but_stopped) else ("MOYEN" if no_terminal or missing else ("FAIBLE" if removed else "NON ÉVALUABLE"))
        notes = []
        if not removed:
            notes.append("aucune sortie enregistrée : un univers sans radiation, fusion ni faillite sur plusieurs années est suspect (biais de survie)")
        if removed_missing:
            notes.append("des actifs sortis de l'univers n'ont AUCUNE donnée : les résultats sont biaisés vers les survivants")
        return {"universe": self.name, "n_members": len(listed), "n_with_data": len(listed & have), "missing_data": missing, "removed": removed,
                "removed_without_data": removed_missing, "removed_without_terminal_return": sorted(no_terminal),
                "series_stopped_without_recorded_exit": never_removed_but_stopped, "survivorship_risk": risk, "notes": notes}
