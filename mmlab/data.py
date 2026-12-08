"""Connecteurs de données, données de démonstration synthétiques et contrôles qualité.

Un connecteur ne fait QUE récupérer des données brutes. La normalisation propre à chaque
marché (dividendes, roulement des contrats...) est dans `markets.py`.

IMPORTANT : l'univers synthétique sert à vérifier la mécanique du système (contrôles négatifs
et positifs). Il ne dit rien sur la rentabilité réelle d'une stratégie sur de vrais marchés.
"""
from __future__ import annotations

import hashlib
import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .markets import OHLC, MarketSpec


# ---------------------------------------------------------------------------
# Connecteurs
# ---------------------------------------------------------------------------
def _utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _slice(df: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    if start is not None:
        df = df[df.index >= _utc(start)]
    if end is not None:
        df = df[df.index <= _utc(end)]
    return df


class DataConnector(ABC):
    """Interface commune : toute source de données (fichier, API, base) l'implémente."""

    @abstractmethod
    def fetch(self, symbol: str, start=None, end=None) -> pd.DataFrame:
        """Retourne des données BRUTES indexées par date (DatetimeIndex)."""


class CSVConnector(DataConnector):
    """Lit `<dossier>/<symbole>.csv` (colonne de dates + colonnes de prix en minuscules/majuscules).

    Les dates sans fuseau sont supposées en UTC : à vérifier auprès du fournisseur.
    """

    def __init__(self, directory, date_col: str = "date"):
        self.directory = Path(directory)
        self.date_col = date_col.lower()

    def fetch(self, symbol, start=None, end=None):
        df = pd.read_csv(self.directory / f"{symbol}.csv")
        df.columns = [c.strip().lower() for c in df.columns]
        df[self.date_col] = pd.to_datetime(df[self.date_col], utc=True)
        df = df.set_index(self.date_col).sort_index()
        df.index.name = None
        return _slice(df, start, end)


# ---------------------------------------------------------------------------
# Univers synthétique
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SynthSpec:
    market: str
    beta: float  # chargement sur le facteur global (risque commun)
    vol_calm: float  # volatilité annuelle en régime calme
    vol_stress: float  # volatilité annuelle en régime de stress
    mu: float  # rendement annuel de prix
    tail_df: float = 5.0  # queues épaisses (Student)
    trend_strength: float = 0.0  # >0 : tendance lente INJECTÉE (contrôle positif)
    trend_halflife: int = 60
    trend_end: str | None = None  # date (incluse) à partir de laquelle la tendance injectée disparaît : changement de régime
    gap_share: float = 0.25  # part de la variance réalisée entre clôture et ouverture
    start_price: float = 100.0
    base_volume: float = 1e6
    trend_flip: str | None = None  # 0.3.0 : date (incluse) à partir de laquelle la RELATION s'inverse (tendance → retour à la moyenne ; mêmes tirages)
    vol_shift_date: str | None = None  # 0.3.0 : date à partir de laquelle la volatilité est multipliée par `vol_shift_mult` (changement de régime)
    vol_shift_mult: float = 1.0


SYNTH_SYMBOLS: dict[str, SynthSpec] = {
    "EQ_ETF": SynthSpec("equity", 0.65, 0.13, 0.30, 0.07, 5.0, gap_share=0.30, start_price=100.0, base_volume=2e6),
    "FX_PAIR": SynthSpec("fx", 0.15, 0.07, 0.12, -0.015, 6.0, gap_share=0.05, start_price=1.10),
    "CRYPTO_BTC": SynthSpec("crypto", 0.35, 0.55, 1.00, 0.15, 3.5, gap_share=0.02, start_price=10000.0),
    "FUT_INDEX": SynthSpec("futures", 0.90, 0.14, 0.32, 0.06, 5.0, gap_share=0.30, start_price=4000.0, base_volume=5e5),
    # Contrôle positif : une tendance lente est volontairement injectée.
    "CRYPTO_TREND_CTRL": SynthSpec("crypto", 0.30, 0.55, 1.00, 0.15, 3.5, trend_strength=0.18, gap_share=0.02, start_price=100.0),
}
CONTROL_SYMBOLS = ("CRYPTO_TREND_CTRL",)


def _markov_states(n: int, rng: np.random.Generator, p_cs: float, p_sc: float) -> np.ndarray:
    """Chaîne de Markov à deux états : 0 = calme, 1 = stress."""
    u = rng.random(n)
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        s[t] = int(u[t] < p_cs) if s[t - 1] == 0 else int(u[t] >= p_sc)
    return s


def _std_t(rng: np.random.Generator, n: int, df: float) -> np.ndarray:
    """Innovations de Student à variance unitaire."""
    return rng.standard_t(df, n) * np.sqrt((df - 2.0) / df)


def _third_friday(year: int, month: int) -> pd.Timestamp:
    d = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
    return d + pd.Timedelta(days=(4 - d.dayofweek) % 7 + 14)


class SyntheticUniverse:
    """Univers de marchés simulés partageant un facteur de risque et des régimes de stress communs.

    Le partage du facteur crée des corrélations réalistes (qui montent en période de stress),
    nécessaires pour étudier la diversification entre marchés.
    """

    def __init__(self, seed: int = 7, start: str = "2012-01-02", end: str = "2025-12-31"):
        self.seed = seed
        self.days = pd.date_range(start, end, freq="D", tz="UTC")
        rng = np.random.default_rng(seed)
        n = len(self.days)
        self.stress = _markov_states(n, rng, 0.006, 0.03)
        self.factor = _std_t(rng, n, 5.0)

    def rng_for(self, name: str) -> np.random.Generator:
        return np.random.default_rng([self.seed, zlib.crc32(name.encode())])

    def simulate(self, symbol: str, spec: SynthSpec | None = None) -> tuple[pd.DataFrame, dict]:
        """Barres OHLCV « vraies » (déjà ajustées) + variables auxiliaires de simulation."""
        spec = spec or SYNTH_SYMBOLS[symbol]
        from .markets import get_market

        mk = get_market(spec.market)
        mask = np.ones(len(self.days), dtype=bool) if mk.calendar == "all_days" else (self.days.dayofweek < 5)
        idx = self.days[mask]
        st, fac = self.stress[mask], self.factor[mask]
        n, ppy = len(idx), mk.periods_per_year
        rng = self.rng_for(symbol)

        vol_ann = np.where(st == 1, spec.vol_stress, spec.vol_calm)
        if spec.vol_shift_date is not None:  # changement de régime de volatilité : mêmes tirages, amplitude modifiée après la date
            vol_ann = np.where(idx >= pd.Timestamp(spec.vol_shift_date, tz="UTC"), vol_ann * spec.vol_shift_mult, vol_ann)
        sig = vol_ann / np.sqrt(ppy)
        lam = np.where(st == 1, min(0.9, 1.5 * spec.beta), spec.beta)
        z = lam * fac + np.sqrt(1.0 - lam**2) * _std_t(rng, n, spec.tail_df)
        mu_d = spec.mu / ppy - 0.5 * sig**2
        if spec.trend_strength > 0:  # tendance lente (AR(1)) : effet exploitable injecté
            rho = 0.5 ** (1.0 / spec.trend_halflife)
            eta = spec.trend_strength * sig.mean() * np.sqrt(1 - rho**2)
            shocks = rng.standard_normal(n) * eta
            drift = np.zeros(n)
            for t in range(1, n):
                drift[t] = rho * drift[t - 1] + shocks[t]
            if spec.trend_end is not None:  # changement de régime : mêmes tirages aléatoires, effet supprimé après la date
                drift[idx >= pd.Timestamp(spec.trend_end, tz="UTC")] = 0.0
            flip_at = None
            if spec.trend_flip is not None:  # inversion de la RELATION : la tendance lente est remplacée par un retour à la moyenne
                flip_at = int(np.searchsorted(idx.values, np.datetime64(pd.Timestamp(spec.trend_flip, tz="UTC").tz_convert(None))))
                drift[flip_at:] = 0.0
            mu_d = mu_d + drift
        total = mu_d + sig * z  # rendement logarithmique de la barre
        if spec.trend_strength > 0 and spec.trend_flip is not None and flip_at is not None:
            # Après la date : r_t = bruit − φ · (moyenne des 10 derniers rendements). Les mêmes variables (momentum) qui prédisaient la
            # hausse prédisent désormais la baisse, avec une amplitude comparable (φ = 1 pour une force de 0,5 ; écart-type de la
            # composante prévisible ≈ φ·σ/√10 ≈ 0,32 σ).
            phi = min(1.0, 2.0 * spec.trend_strength)
            for t in range(max(flip_at, 10), n):
                total[t] -= phi * total[t - 10: t].mean()
        g = spec.gap_share
        gap = g * sig * z + np.sqrt(g * (1 - g)) * sig * rng.standard_normal(n)
        close = spec.start_price * np.exp(np.cumsum(total))
        prev = np.r_[spec.start_price, close[:-1]]
        open_ = prev * np.exp(gap)
        scale = 0.5 * sig * np.sqrt(1 - g)
        high = np.maximum(open_, close) * np.exp(np.abs(rng.standard_normal(n)) * scale)
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.standard_normal(n)) * scale)
        volume = spec.base_volume * np.exp(0.4 * rng.standard_normal(n)) * (1.0 + st)
        bars = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx
        )
        return bars, {"sigma": sig, "vol_ann": vol_ann, "stress": st}


class SyntheticConnector(DataConnector):
    """Fournit, pour chaque marché, des données BRUTES avec leurs particularités :
    dividendes + fractionnement (actions), bid/ask + carry (forex), funding (crypto),
    contrats successifs (futures)."""

    def __init__(self, universe: SyntheticUniverse, specs: dict[str, SynthSpec] | None = None):
        self.universe = universe
        self.specs = {**SYNTH_SYMBOLS, **(specs or {})}  # specs : symboles supplémentaires (ex. changement de régime)

    @staticmethod
    def market_of(symbol: str) -> str:
        return SYNTH_SYMBOLS[symbol].market

    def fetch(self, symbol, start=None, end=None):
        spec = self.specs[symbol]
        adj, aux = self.universe.simulate(symbol, spec)
        raw = getattr(self, f"_{spec.market}")(symbol, adj, aux)
        return _slice(raw, start, end)

    # -- actions : on « désajuste » les prix pour retrouver des données brutes réalistes
    def _equity(self, symbol, adj, aux):
        n = len(adj)
        yld, split = np.zeros(n), np.ones(n)
        yld[40::63] = 0.004  # dividende trimestriel (0,4 % du cours)
        split[int(0.45 * n)] = 2.0  # un fractionnement 2 pour 1
        rev = np.cumprod(((1 - yld) / split)[::-1])[::-1]
        cum = np.r_[rev[1:], 1.0]  # produit des événements strictement postérieurs
        raw = adj.copy()
        for col in OHLC:
            raw[col] = adj[col].to_numpy() / cum
        split_after = np.r_[np.cumprod(split[::-1])[::-1][1:], 1.0]
        raw["volume"] = adj["volume"].to_numpy() / split_after
        raw["dividend"] = np.nan_to_num(yld * raw["close"].shift(1).to_numpy())
        raw["split"] = split
        return raw

    def _fx(self, symbol, adj, aux):
        rng, n = self.universe.rng_for(symbol + "/fx"), len(adj)
        dev = np.zeros(n)
        noise = rng.standard_normal(n) * 0.0004
        for t in range(1, n):
            dev[t] = 0.995 * dev[t - 1] + noise[t]
        raw = adj.copy()
        spread_bps = np.maximum(0.4, 0.6 + 0.8 * (aux["vol_ann"] / self.specs[symbol].vol_calm - 1.0))
        raw["spread"] = raw["close"] * spread_bps * 1e-4
        raw["carry"] = 0.015 + dev  # le rendement du change simulé (mu = -1,5 %) compense le carry moyen
        return raw

    def _crypto(self, symbol, adj, aux):
        rng, n = self.universe.rng_for(symbol + "/fund"), len(adj)
        r = np.log(adj["close"]).diff().fillna(0.0)
        ema = r.ewm(span=20, adjust=False).mean().to_numpy() / aux["sigma"]
        raw = adj.copy()
        raw["funding"] = 0.00015 + 0.0005 * np.tanh(ema / 0.3) + rng.standard_normal(n) * 0.00003
        return raw

    def _futures(self, symbol, adj, aux):
        carry_rate = 0.025  # contango : coût de portage annuel
        idx = adj.index
        exps = [_third_friday(y, m) for y in range(idx[0].year, idx[-1].year + 2) for m in (3, 6, 9, 12)]
        parts = []
        for k, exp in enumerate(exps):
            lo = exps[k - 2] if k >= 2 else idx[0]
            m = (idx >= lo) & (idx < exp)
            if not m.any():
                continue
            sub = adj[m]
            ttl = (exp - sub.index).days.to_numpy()
            fac = np.exp(carry_rate * ttl / 365.0)
            is_front = (sub.index >= exps[k - 1]) if k >= 1 else np.ones(len(sub), dtype=bool)
            front_share = np.clip(ttl / 60.0, 0.15, 1.0)
            share = np.where(is_front, front_share, 1.0 - front_share)
            part = pd.DataFrame(
                {
                    "contract": f"FUT{exp:%Y%m}",
                    "expiry": exp,
                    **{c: sub[c].to_numpy() * fac for c in OHLC},
                    "volume": sub["volume"].to_numpy() * share,
                },
                index=sub.index,
            )
            parts.append(part)
        return pd.concat(parts).sort_index()


# ---------------------------------------------------------------------------
# Contrôles qualité
# ---------------------------------------------------------------------------
@dataclass
class Issue:
    code: str
    severity: str  # "error" bloque le moteur ; "warning" est signalé dans le rapport
    count: int
    detail: str = ""


@dataclass
class QualityReport:
    symbol: str
    market: str
    n_rows: int
    start: str
    end: str
    issues: list

    @property
    def ok(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol, "market": self.market, "n_rows": self.n_rows,
            "start": self.start, "end": self.end, "ok": self.ok,
            "issues": [vars(i) for i in self.issues],
        }

    def summary(self) -> str:
        if not self.issues:
            return "aucun problème"
        return "; ".join(f"{i.code}({i.count})" for i in self.issues)


class DataQualityError(ValueError):
    pass


def data_fingerprint(df: pd.DataFrame) -> str:
    """Empreinte du jeu de données : permet de prouver quelles données ont servi à une expérience."""
    h = pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
    return hashlib.sha256(h).hexdigest()[:16]


def check_bars(
    bars: pd.DataFrame,
    market: MarketSpec,
    symbol: str = "",
    max_abs_logret: float = 0.4,
    expected_end=None,
) -> QualityReport:
    """Vérifie dates, doublons, valeurs manquantes, cohérence OHLC, trous de calendrier,
    rendements extrêmes (fractionnement non ajusté ?), séries arrêtées prématurément."""
    issues: list[Issue] = []

    def add(code, sev, count, detail=""):
        if count:
            issues.append(Issue(code, sev, int(count), detail))

    idx = bars.index
    if not isinstance(idx, pd.DatetimeIndex) or len(bars) == 0:
        add("index_invalide", "error", 1, "index non temporel ou vide")
        return QualityReport(symbol, market.name, len(bars), "", "", issues)

    if idx.tz is None:
        add("index_sans_fuseau", "error", 1, "horodatages sans fuseau : convertir explicitement en UTC")
    elif str(idx.tz) != "UTC":
        add("index_non_utc", "warning", 1, str(idx.tz))
    add("horodatages_dupliques", "error", idx.duplicated().sum())
    if not idx.is_monotonic_increasing:
        add("index_non_trie", "error", 1)

    ohlc = bars[OHLC]
    add("valeurs_manquantes", "error", ohlc.isna().any(axis=1).sum())
    add("prix_non_positifs", "error", (ohlc <= 0).any(axis=1).sum())
    hi_bad = bars["high"] < bars[["open", "close"]].max(axis=1) * (1 - 1e-9)
    lo_bad = bars["low"] > bars[["open", "close"]].min(axis=1) * (1 + 1e-9)
    add("ohlc_incoherent", "error", (hi_bad | lo_bad).sum(), "high < max(open, close) ou low > min(open, close)")

    idx_utc = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    # Fréquence : chaque marché attend des bougies d'une durée précise (24 h ; 4 h pour crypto4h). Des bougies quotidiennes importées dans un marché
    # de 4 h (ou l'inverse) donneraient des variables absurdes SANS erreur apparente : on bloque.
    exp_h = float(getattr(market, "bar_hours", 24.0))
    if len(idx_utc) > 2:
        med_h = float(pd.Series(idx_utc).diff().dt.total_seconds().median() / 3600.0)
        if abs(med_h - exp_h) > 0.05 * exp_h:
            add("frequence_incorrecte", "error", 1, f"barres espacées de {med_h:g} h (médiane) alors que le marché « {market.name} » attend des bougies de {exp_h:g} h")
    if exp_h < 20 and len(idx_utc) > 2:
        grid = pd.date_range(idx_utc.min(), idx_utc.max(), freq=pd.Timedelta(hours=exp_h))
        miss = len(grid.difference(idx_utc))
        share_b = miss / max(len(grid), 1)
        if share_b > 0.005:
            add("trous_barres", "error" if share_b > 0.05 else "warning", miss, f"{share_b:.1%} des barres attendues")
    days = idx_utc.normalize().unique()
    expected = pd.date_range(days.min(), days.max(), freq="D" if market.calendar == "all_days" else "B")
    share = len(expected.difference(days)) / max(len(expected), 1)
    warn_at, err_at = (0.005, 0.05) if market.calendar == "all_days" else (0.05, 0.20)
    if share > warn_at:
        add("trous_calendrier", "error" if share > err_at else "warning", round(share * len(expected)), f"{share:.1%} des dates attendues")

    lr = np.log(bars["close"]).diff().abs()
    big = lr[lr > max_abs_logret]
    add("rendements_extremes", "warning", len(big), "dates : " + ", ".join(d.strftime("%Y-%m-%d") for d in big.index[:3]) + " (fractionnement non ajusté ?)")
    stale = (bars["close"].diff() == 0).astype(int).rolling(6).sum() == 6
    add("prix_figes", "warning", stale.sum(), "6 clôtures identiques consécutives")
    if "volume" in bars and bars["volume"].notna().any():
        add("volume_nul_frequent", "warning", int((bars["volume"] <= 0).mean() > 0.2), "plus de 20 % de volumes nuls")
    if expected_end is not None and idx_utc.max() < _utc(expected_end) - pd.Timedelta(days=5):
        add("serie_arretee", "warning", 1, "fin de série prématurée : radiation possible (biais du survivant)")

    return QualityReport(symbol, market.name, len(bars), str(idx_utc.min().date()), str(idx_utc.max().date()), issues)


def clean_bars(bars: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Corrections SÛRES et journalisées : fuseau, tri, doublons, lignes invalides."""
    out, actions = bars.copy(), []
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
        actions.append("index localisé en UTC (hypothèse : horodatages déjà en UTC)")
    elif str(out.index.tz) != "UTC":
        out.index = out.index.tz_convert("UTC")
        actions.append("index converti en UTC")
    if not out.index.is_monotonic_increasing:
        out = out.sort_index()
        actions.append("tri chronologique")
    dup = out.index.duplicated(keep="last")
    if dup.any():
        out = out[~dup]
        actions.append(f"{int(dup.sum())} doublon(s) supprimé(s) (dernier conservé)")
    bad = out[OHLC].isna().any(axis=1) | (out[OHLC] <= 0).any(axis=1)
    if bad.any():
        out = out[~bad]
        actions.append(f"{int(bad.sum())} ligne(s) invalide(s) supprimée(s)")
    return out, actions


@dataclass
class Dataset:
    market: MarketSpec
    symbol: str
    bars: pd.DataFrame
    quality: QualityReport
    data_hash: str
    cleaning: list


def load_dataset(connector: DataConnector, market: MarketSpec, symbol: str, start=None, end=None, strict: bool = True) -> Dataset:
    """Chaîne complète : connecteur → normalisation du marché → nettoyage → contrôle qualité."""
    raw = connector.fetch(symbol, start, end)
    bars, actions = clean_bars(market.normalize(raw))
    report = check_bars(bars, market, symbol, expected_end=end)
    if strict and not report.ok:
        raise DataQualityError(f"{symbol} : {report.summary()}")
    return Dataset(market, symbol, bars, report, data_fingerprint(bars), actions)
