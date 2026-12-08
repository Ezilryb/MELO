"""Coûts par marché et scénarios défavorables.

Les coûts de base de `markets.py` sont des HYPOTHÈSES DE DÉMONSTRATION : à calibrer sur le courtier ou la plateforme réellement
visés. Ce module ajoute des SCÉNARIOS (base, défavorable, stress) appliqués au même simulateur, pour mesurer si un résultat
survit à des coûts plus élevés, et des mesures de capacité d'exécution (volume disponible) pour le suivi.

NON COUVERT (et déclaré tel dans chaque rapport) : impact de marché, carnet d'ordres, file d'attente, microstructure
intrajournalière, refus d'ordres, limites de court-circuit/emprunt réelles, fiscalité. Si un volume est disponible, une
estimation de capacité est fournie ; sinon la capacité n'est pas modélisée.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .markets import MarketSpec

NOT_COVERED = (
    "impact de marché (le prix ne réagit pas à nos ordres)",
    "carnet d'ordres et microstructure intrajournalière (barres quotidiennes uniquement)",
    "capacité : seulement estimée si le volume est fourni (voir `capacity_estimate`)",
    "refus d'ordres, indisponibilité de l'emprunt de titres, interruptions de plateforme",
    "fiscalité et frais de change du compte",
)


@dataclass(frozen=True)
class CostScenario:
    name: str
    trade_mult: float = 1.0  # multiplie commissions, spread et glissement (coûts de transaction)
    holding_mult: float = 1.0  # multiplie les coûts de détention PAYÉS (financement, emprunt, funding) ; jamais les revenus
    extra_slippage_bps: float = 0.0  # glissement additionnel par côté : liquidité dégradée
    description: str = ""


SCENARIOS = {
    "base": CostScenario("base", description="hypothèses de `markets.py` (à calibrer sur le courtier réel)"),
    "adverse": CostScenario("adverse", trade_mult=2.0, holding_mult=1.5, extra_slippage_bps=1.0,
                            description="coûts de transaction ×2, détention ×1,5, +1 bp de glissement par côté"),
    "stress": CostScenario("stress", trade_mult=3.0, holding_mult=2.0, extra_slippage_bps=3.0,
                           description="coûts de transaction ×3, détention ×2, +3 bp de glissement par côté (liquidité dégradée)"),
}


class ScenarioMarket:
    """Enveloppe d'une spécification de marché qui applique un scénario de coûts ; tout le reste est délégué."""

    def __init__(self, market: MarketSpec, scenario: CostScenario):
        self._m, self.scenario = market, scenario

    def __getattr__(self, name):
        return getattr(self._m, name)

    def trade_cost_rate(self, bars: pd.DataFrame) -> pd.Series:
        return self._m.trade_cost_rate(bars) * self.scenario.trade_mult + self.scenario.extra_slippage_bps * 1e-4

    def roll_cost_rate(self, bars: pd.DataFrame) -> pd.Series:
        return self._m.roll_cost_rate(bars) * self.scenario.trade_mult

    def holding_cost_rate(self, bars: pd.DataFrame, held: pd.Series) -> pd.Series:
        h = self._m.holding_cost_rate(bars, held)
        return h.where(h <= 0, h * self.scenario.holding_mult)  # le stress amplifie les coûts, pas les revenus


def scenario_market(market: MarketSpec, scenario: str | CostScenario = "base") -> MarketSpec:
    sc = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    return market if (sc.trade_mult == 1.0 and sc.holding_mult == 1.0 and sc.extra_slippage_bps == 0.0) else ScenarioMarket(market, sc)


def estimated_costs(bars: pd.DataFrame, market: MarketSpec, horizon: int = 1, scenario: str = "base") -> tuple[pd.Series, pd.Series]:
    """Coût estimé, par barre de décision, d'ouvrir une exposition longue / courte (fractions du notionnel).

    = coût de transaction d'UN côté + coût de détention sur l'horizon (financement, emprunt, funding : différents à l'achat et à la vente).
    Le coût de sortie est facturé quand la position est réellement fermée par le simulateur.
    """
    m = scenario_market(market, scenario)
    one = pd.Series(1.0, index=bars.index)
    trade = m.trade_cost_rate(bars)
    hold_long = m.holding_cost_rate(bars, one).fillna(0.0)
    hold_short = m.holding_cost_rate(bars, -one).fillna(0.0)
    return trade + horizon * hold_long, trade + horizon * hold_short


def capacity_estimate(bars: pd.DataFrame, aum: float, participation: float = 0.01, window: int = 60) -> dict:
    """Capacité simulée : part du volume journalier (en valeur) que représenterait un ordre de la taille du capital `aum`.

    Estimation grossière (volume moyen glissant × cours de clôture). Sans volume : `available=False`, capacité non modélisée.
    """
    if "volume" not in bars or not bars["volume"].notna().any() or (bars["volume"] <= 0).mean() > 0.5:
        return {"available": False, "note": "volume indisponible : capacité non modélisée"}
    adv = (bars["volume"] * bars["close"]).rolling(window, min_periods=window // 2).median()
    share = aum / adv
    return {"available": True, "aum": float(aum), "participation_limit": participation, "median_share_of_adv": float(share.median()),
            "share_of_bars_above_limit": float((share > participation).mean()), "note": "approximation ; aucun impact de marché modélisé"}


def execution_capacity_series(bars: pd.DataFrame, window: int = 60) -> pd.Series:
    """Valeur échangée médiane glissante (capacité d'exécution disponible) : son érosion est suivie par le monitoring."""
    if "volume" not in bars or not bars["volume"].notna().any():
        return pd.Series(np.nan, index=bars.index)
    return (bars["volume"] * bars["close"]).rolling(window, min_periods=window // 2).median()
