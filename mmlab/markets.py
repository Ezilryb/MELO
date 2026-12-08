"""Règles propres à chaque marché (Phase 8).

Principe d'architecture : le moteur de recherche est COMMUN ; tout ce qui diffère d'un
marché à l'autre (normalisation des données brutes, coûts, financement, calendrier) est
isolé dans ce module.

Conventions
-----------
* Barres normalisées : index DatetimeIndex en UTC ; colonnes open/high/low/close/volume,
  plus des colonnes facultatives propres au marché (spread, carry, funding, roll...).
* Tous les coûts sont des FRACTIONS du notionnel (1 bp = 1e-4).
* Les valeurs par défaut sont des HYPOTHÈSES DE DÉMONSTRATION, à calibrer sur le courtier
  ou la plateforme réellement utilisés avant toute conclusion.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

OHLC = ["open", "high", "low", "close"]


def _before_event_factor(event_factor: pd.Series) -> pd.Series:
    """Facteur cumulé à appliquer aux barres STRICTEMENT antérieures à chaque événement.

    event_factor[t] = coefficient de l'événement daté t (1.0 s'il n'y en a pas).
    Retour[t] = produit des coefficients des événements datés après t.
    """
    rev = event_factor.iloc[::-1].cumprod().iloc[::-1]  # produit des événements >= t
    return rev.shift(-1).fillna(1.0)  # produit des événements > t


@dataclass
class MarketSpec:
    """Spécification générique d'un marché. Les sous-classes ajoutent leurs règles."""

    name: str = "generic"
    label: str = "Générique"
    periods_per_year: int = 252
    calendar: str = "weekdays"  # "weekdays" ou "all_days"
    allow_short: bool = True
    commission_bps: float = 1.0
    half_spread_bps: float = 1.0
    slippage_bps: float = 1.0
    bar_hours: float = 24.0  # durée d'une barre : 24 = quotidienne ; 4 = bougies de 4 heures

    @property
    def bars_per_day(self) -> float:
        return 24.0 / float(self.bar_hours)

    # -- données -------------------------------------------------------
    def normalize(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Convertit les données brutes d'un connecteur en barres standard."""
        missing = [c for c in OHLC if c not in raw.columns]
        if missing:
            raise ValueError(f"Marché '{self.name}' : colonnes manquantes {missing}")
        bars = raw.copy()
        if "volume" not in bars.columns:
            bars["volume"] = np.nan
        return bars

    def extra_features(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Variables explicatives propres au marché (toujours causales)."""
        return pd.DataFrame(index=bars.index)

    # -- coûts ---------------------------------------------------------
    def trade_cost_rate(self, bars: pd.DataFrame) -> pd.Series:
        """Coût d'un côté (achat OU vente) par unité de notionnel échangé."""
        rate = (self.commission_bps + self.half_spread_bps + self.slippage_bps) * 1e-4
        return pd.Series(rate, index=bars.index, dtype=float)

    def holding_cost_rate(self, bars: pd.DataFrame, held: pd.Series) -> pd.Series:
        """Coût de détention par barre (financement, emprunt, funding, swap).

        Positif = coût ; négatif = revenu. `held` = position détenue pendant la barre.
        """
        return pd.Series(0.0, index=bars.index)

    def roll_cost_rate(self, bars: pd.DataFrame) -> pd.Series:
        """Coût de roulement par unité de position reportée (futures uniquement)."""
        return pd.Series(0.0, index=bars.index)

    def cost_assumptions(self) -> dict:
        """Hypothèses lisibles, pour le rapport."""
        return {
            "commission (bps/côté)": self.commission_bps,
            "demi-spread (bps/côté)": self.half_spread_bps,
            "glissement (bps/côté)": self.slippage_bps,
        }


@dataclass
class EquityMarket(MarketSpec):
    """Actions / ETF : dividendes, fractionnements, emprunt des titres vendus à découvert."""

    name: str = "equity"
    label: str = "Actions / ETF"
    periods_per_year: int = 252
    allow_short: bool = False  # par défaut : long ou en espèces (cas client le plus courant)
    commission_bps: float = 1.0
    half_spread_bps: float = 2.0
    slippage_bps: float = 1.0
    borrow_bps_annual: float = 50.0

    def normalize(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Ajuste les prix des dividendes et fractionnements (rendement total, ajusté vers l'arrière)."""
        bars = super().normalize(raw)
        zero = pd.Series(0.0, index=bars.index)
        one = pd.Series(1.0, index=bars.index)
        div = bars["dividend"].fillna(0.0) if "dividend" in bars else zero
        split = bars["split"].fillna(1.0) if "split" in bars else one
        prev_close = bars["close"].shift(1)
        div_factor = (1.0 - div / prev_close).where(div > 0, 1.0).fillna(1.0)
        cum = _before_event_factor(div_factor / split)
        for col in OHLC:
            bars[col] = bars[col] * cum
        bars["volume"] = bars["volume"] * _before_event_factor(split)
        return bars.drop(columns=[c for c in ("dividend", "split") if c in bars.columns])

    def holding_cost_rate(self, bars, held):
        short = (-held).clip(lower=0.0)
        return short * self.borrow_bps_annual * 1e-4 / self.periods_per_year

    def cost_assumptions(self) -> dict:
        d = super().cost_assumptions()
        d["emprunt des positions courtes (bps/an)"] = self.borrow_bps_annual
        return d


@dataclass
class FXMarket(MarketSpec):
    """Forex : cotation bid/ask (spread variable), sessions 5 jours, swap overnight."""

    name: str = "fx"
    label: str = "Forex"
    periods_per_year: int = 260
    commission_bps: float = 0.2
    half_spread_bps: float = 0.5  # utilisé seulement si la colonne `spread` est absente
    slippage_bps: float = 0.5
    swap_markup_bps_annual: float = 50.0

    def trade_cost_rate(self, bars):
        fixed = (self.commission_bps + self.slippage_bps) * 1e-4
        if "spread" in bars.columns:
            half = 0.5 * bars["spread"] / bars["close"]
        else:
            half = self.half_spread_bps * 1e-4
        return (fixed + half) * pd.Series(1.0, index=bars.index)

    def holding_cost_rate(self, bars, held):
        # jours calendaires jusqu'à la barre suivante (le week-end compte pour 3 jours)
        idx = bars.index.to_series()
        days = (idx.shift(-1) - idx).dt.days.fillna(1).astype(float)
        carry = bars["carry"] if "carry" in bars.columns else pd.Series(0.0, index=bars.index)
        income = held * carry * days / 365.0
        markup = held.abs() * self.swap_markup_bps_annual * 1e-4 * days / 365.0
        return -(income - markup)

    def extra_features(self, bars):
        out = pd.DataFrame(index=bars.index)
        if "carry" in bars.columns:
            out["carry"] = bars["carry"]
        return out

    def cost_assumptions(self) -> dict:
        d = super().cost_assumptions()
        d["demi-spread (bps/côté)"] = "variable (colonne spread des données)"
        d["majoration du swap (bps/an)"] = self.swap_markup_bps_annual
        return d


@dataclass
class CryptoMarket(MarketSpec):
    """Cryptomonnaies : marché continu 24/7, frais de plateforme, funding des perpétuels."""

    name: str = "crypto"
    label: str = "Cryptomonnaies"
    periods_per_year: int = 365
    calendar: str = "all_days"
    commission_bps: float = 5.0
    half_spread_bps: float = 1.0
    slippage_bps: float = 2.0

    def holding_cost_rate(self, bars, held):
        # funding positif : les positions longues paient les positions courtes
        funding = bars["funding"] if "funding" in bars.columns else 0.0
        return held * funding

    def extra_features(self, bars):
        out = pd.DataFrame(index=bars.index)
        if "funding" in bars.columns:
            out["funding_lag1"] = bars["funding"].shift(1)  # décalage prudent
        return out

    def cost_assumptions(self) -> dict:
        d = super().cost_assumptions()
        d["funding"] = "payé selon la colonne funding des données"
        return d


def build_continuous_futures(raw: pd.DataFrame, roll_days: int = 7) -> pd.DataFrame:
    """Construit une série continue ajustée (méthode du ratio) à partir de contrats successifs.

    `raw` : index = date ; colonnes contract, expiry, open, high, low, close, volume
    (plusieurs lignes par date). Règle de roulement : on bascule sur le contrat suivant
    lorsque l'échéance du contrat courant est à `roll_days` jours calendaires ou moins.
    L'ajustement par ratio supprime l'écart de prix du roulement : il n'est jamais compté
    comme un gain ou une perte ; le coût de roulement est facturé séparément.
    """
    need = {"contract", "expiry", "open", "high", "low", "close", "volume"}
    miss = need - set(raw.columns)
    if miss:
        raise ValueError(f"Futures : colonnes manquantes {sorted(miss)}")
    df = raw.copy()
    df.index.name = "date"
    df = df.reset_index()
    df["expiry"] = pd.to_datetime(df["expiry"], utc=True)
    df["ttl"] = (df["expiry"] - df["date"]).dt.days
    eligible = df[df["ttl"] > roll_days].sort_values(["date", "expiry"])
    active = eligible.groupby("date", sort=True).head(1).set_index("date")
    if active.empty:
        raise ValueError("Futures : aucun contrat éligible")

    contract = active["contract"]
    roll = (contract != contract.shift(1)) & contract.shift(1).notna()
    close_lookup = df.set_index(["date", "contract"])["close"]
    ratio = pd.Series(1.0, index=active.index)
    dates = active.index
    for i in np.flatnonzero(roll.to_numpy()):
        d_prev, old, new = dates[i - 1], contract.iloc[i - 1], contract.iloc[i]
        try:
            ratio.iloc[i] = close_lookup.loc[(d_prev, new)] / close_lookup.loc[(d_prev, old)]
        except KeyError as exc:
            raise ValueError(
                f"Roulement {old}->{new} impossible le {d_prev.date()} : contrat non coté"
            ) from exc
    cum = _before_event_factor(ratio)

    out = pd.DataFrame(index=active.index)
    for col in OHLC:
        out[col] = active[col] * cum
    out["volume"] = active["volume"]
    out["close_raw"] = active["close"]  # prix réel du contrat : sert au calcul des coûts
    out["roll"] = roll.astype(float)
    out["contract"] = contract
    return out


@dataclass
class FuturesMarket(MarketSpec):
    """Futures : échéances, contrats successifs, taille de contrat, coûts de roulement."""

    name: str = "futures"
    label: str = "Futures"
    periods_per_year: int = 252
    multiplier: float = 50.0
    tick_size: float = 0.25
    commission_per_contract: float = 1.0  # par côté, en devise de cotation
    half_spread_ticks: float = 0.5
    slippage_ticks: float = 0.5
    roll_spread_ticks: float = 1.0  # coût du spread calendaire
    roll_days_before_expiry: int = 7

    def normalize(self, raw: pd.DataFrame) -> pd.DataFrame:
        return build_continuous_futures(raw, self.roll_days_before_expiry)

    def _notional(self, bars: pd.DataFrame) -> pd.Series:
        return bars["close_raw"] * self.multiplier

    def trade_cost_rate(self, bars):
        ticks = (self.half_spread_ticks + self.slippage_ticks) * self.tick_size * self.multiplier
        return (self.commission_per_contract + ticks) / self._notional(bars)

    def roll_cost_rate(self, bars):
        cost = 2 * self.commission_per_contract + self.roll_spread_ticks * self.tick_size * self.multiplier
        return bars["roll"] * cost / self._notional(bars)

    def cost_assumptions(self) -> dict:
        return {
            "commission ($/contrat/côté)": self.commission_per_contract,
            "demi-spread (ticks)": self.half_spread_ticks,
            "glissement (ticks)": self.slippage_ticks,
            "spread calendaire au roulement (ticks)": self.roll_spread_ticks,
            "multiplicateur / tick": f"{self.multiplier:g} / {self.tick_size:g}",
        }


@dataclass
class Crypto4hMarket(CryptoMarket):
    """Cryptomonnaies en bougies de 4 heures : un second modèle, en parallèle du modèle quotidien, avec six fois plus de lignes par marché.

    Les frais, le demi-écart et le glissement sont ceux d'UNE transaction : ils ne changent pas avec la durée de la barre, mais on en paie six
    fois plus souvent. À 4 heures, l'avantage nécessaire pour couvrir les coûts est donc nettement plus difficile à atteindre qu'à 24 heures.
    """

    name: str = "crypto4h"
    label: str = "Cryptomonnaies (bougies de 4 heures)"
    periods_per_year: int = 2190  # 365 jours × 6 barres
    bar_hours: float = 4.0


_MARKETS = {
    "equity": EquityMarket,
    "fx": FXMarket,
    "crypto": CryptoMarket,
    "crypto4h": Crypto4hMarket,
    "futures": FuturesMarket,
}


def get_market(name: str, **overrides) -> MarketSpec:
    """Instancie la spécification d'un marché, avec d'éventuels paramètres surchargés."""
    try:
        return _MARKETS[name](**overrides)
    except KeyError as exc:
        raise ValueError(f"Marché inconnu '{name}'. Disponibles : {sorted(_MARKETS)}") from exc


def available_markets() -> list[str]:
    return sorted(_MARKETS)
