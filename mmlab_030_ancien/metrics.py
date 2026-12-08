"""Métriques de performance et de risque, avec leurs hypothèses explicites.

Conventions (rapportées telles quelles dans les rapports) :
  * rendements PÉRIODIQUES SIMPLES, nets de coûts ; rendement sans risque pris NUL (performance en excès de liquidités) ;
  * Sharpe annualisé = moyenne / écart-type (ddof = 1) × √(périodes par an du marché) ; il suppose des rendements peu
    autocorrélés, et surestime la qualité quand les queues sont épaisses (voir Sharpe probabiliste / déflaté) ;
  * ES / CVaR 5 % : moyenne des 5 % pires rendements périodiques (valeur négative) ;
  * drawdown maximal : plus forte baisse entre un sommet et un creux de la courbe de capital cumulée.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import BacktestResult, block_stability, max_drawdown, sharpe_ratio, summarize
from .stats import effective_sample_size, expected_shortfall, moments

ASSUMPTIONS = {
    "rendements": "périodiques simples, nets de coûts de transaction et de détention",
    "sans_risque": "nul (performance en excès de liquidités)",
    "sharpe": "moyenne / écart-type (ddof=1) × √(périodes par an) ; hypothèse : autocorrélation faible",
    "es_cvar_5pct": "moyenne des 5 % pires rendements périodiques",
    "drawdown": "sur la courbe de capital cumulée des rendements nets, sans levier",
}


def extended_metrics(res: BacktestResult, start=None, end=None, n_blocks: int = 4) -> dict:
    """Tous les indicateurs demandés par le cahier des charges (§8) sur la fenêtre [start, end[."""
    base = summarize(res, start, end)
    ppy = res.periods_per_year
    m = np.ones(len(res.net), dtype=bool)
    if start is not None:
        m &= res.net.index >= start
    if end is not None:
        m &= res.net.index < end
    net, gross = res.net[m], res.gross[m]
    held, turn = res.held[m], res.turnover[m]
    n = len(net)
    if n < 5:
        return {**base, "note": "moins de 5 observations"}
    skew_, kurt_ = moments(net) if n > 3 else (0.0, 3.0)
    months = net.groupby([net.index.year, net.index.month]).apply(lambda s: float((1.0 + s).prod() - 1.0))
    pnl = net.to_numpy()
    top = np.sort(pnl)[::-1]
    k5 = max(1, int(np.ceil(0.05 * n)))
    pos_total = float(pnl[pnl > 0].sum())
    blocks = block_stability(net, ppy, n_blocks) if n >= 8 else {"block_sharpes": [], "n_positive": 0, "max_share": 1.0}
    return {
        **base,
        "net_return_total": float((1.0 + net).prod() - 1.0), "gross_return_total": float((1.0 + gross).prod() - 1.0),
        "es_5pct": expected_shortfall(net, 0.05), "var_5pct": float(np.quantile(net, 0.05)), "worst_period": float(net.min()),
        "skew": skew_, "kurtosis": kurt_,
        "exposure_mean": float(held.abs().mean()), "exposure_max": float(held.abs().max()),
        "turnover_ann": float(turn.mean() * ppy),
        "costs_paid_total": float((res.trade_cost[m] + res.holding_cost[m]).sum()),  # somme des fractions du capital
        "concentration_top5pct_periods": float(top[:k5].sum() / pos_total) if pos_total > 0 else float("nan"),
        "share_negative_months": float((months < 0).mean()) if len(months) else float("nan"),
        "n_months": int(len(months)),
        "subperiods": blocks, "n_eff": effective_sample_size(net),
    }


def vol_matched(passive_net: pd.Series, strategy_net: pd.Series) -> pd.Series:
    """Référence passive ramenée à la volatilité RÉALISÉE de la stratégie (facteur constant sur la fenêtre commune).

    Sert à comparer rendement, drawdown et ES « à risque égal ». Le Sharpe, lui, ne change pas par mise à l'échelle.
    Le facteur utilise la volatilité de la fenêtre : c'est une convention de comparaison, pas une stratégie négociable.
    """
    idx = strategy_net.index.intersection(passive_net.index)
    a, s = passive_net.reindex(idx), strategy_net.reindex(idx)
    sd_a, sd_s = float(a.std(ddof=1)), float(s.std(ddof=1))
    k = sd_s / sd_a if sd_a > 1e-14 and sd_s > 1e-14 else 0.0
    return a * k


def equal_risk_comparison(strategy_net: pd.Series, passive_net: pd.Series, periods_per_year: int) -> dict:
    """Stratégie contre passif à volatilité égale : rendement annualisé, drawdown et ES comparés."""
    idx = strategy_net.index.intersection(passive_net.index)
    s = strategy_net.reindex(idx)
    p = vol_matched(passive_net, strategy_net).reindex(idx)

    def pack(x: pd.Series) -> dict:
        g = float((1.0 + x).prod())
        n = len(x)
        return {"ann_return": g ** (periods_per_year / n) - 1.0 if n and g > 0 else float("nan"), "ann_vol": float(x.std(ddof=1) * np.sqrt(periods_per_year)),
                "sharpe": sharpe_ratio(x, periods_per_year), "max_dd": max_drawdown(x), "es_5pct": expected_shortfall(x, 0.05)}

    return {"strategy": pack(s), "passive_equal_vol": pack(p), "n": int(len(idx)),
            "convention": "passif multiplié par un facteur constant (volatilité réalisée de la stratégie / volatilité réalisée du passif)"}
