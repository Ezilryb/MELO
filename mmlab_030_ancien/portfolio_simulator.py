"""Simulation de portefeuille multi-actifs, JOINTE et synchronisée.

Pourquoi un composant séparé : additionner a posteriori des backtests par actif (ce que fait `portfolio.run_portfolio`) donne à
chaque actif un capital et un risque qui ignorent les autres. Deux actifs corrélés qui prennent la même position doublent le
risque réel sans que personne ne le voie. Ici, UN capital, UNE covariance estimée sur le PASSÉ SEUL, des contraintes appliquées
au portefeuille, des coûts facturés sur les changements de poids.

Chaîne de décision à chaque clôture t :
    1. exposition SOUHAITÉE de chaque actif (issue de son propre modèle, déjà exprimée en fraction du capital) ;
    2. volatilité du portefeuille souhaité, avec la covariance (rétrécie de Ledoit-Wolf) des rendements jusqu'à t INCLUS ;
    3. réduction proportionnelle si elle dépasse la cible ; plafonds : poids par actif, exposition brute (pas de levier), nette ;
    4. bande de non-négociation : un poids ne bouge que si l'écart dépasse la bande (limite la rotation et les coûts) ;
    5. les poids s'appliquent à partir de la barre t + délai ; coûts de transaction sur |Δ poids|, coûts de détention sur les poids tenus.

Limites : actifs sur le MÊME calendrier (sinon erreur explicite : on ne comble pas les barres manquantes) ; pas d'impact de marché ;
les coûts viennent de `markets.py` (hypothèses de démonstration) et des scénarios de `cost_models.py`.
Trois systèmes de poids à ne pas confondre : variables (dans un modèle), modèles (empilement), ACTIFS (ce module).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from .backtest import BacktestResult, ExecutionModel, extract_trades
from .cost_models import scenario_market
from .data import Dataset
from .metrics import extended_metrics


@dataclass(frozen=True)
class PortfolioPolicy:
    vol_target: float = 0.10  # volatilité annuelle visée du PORTEFEUILLE
    max_gross: float = 1.0  # exposition brute maximale : aucun levier
    max_weight: float = 0.5  # poids absolu maximal par actif
    max_net: float | None = None  # exposition nette maximale (facultatif)
    cov_window: int = 120  # barres de la covariance (passé seul)
    cov_refresh: int = 5  # la covariance est ré-estimée toutes les `cov_refresh` barres
    no_trade_band: float = 0.02  # écart de poids minimal pour négocier
    min_history: int = 60  # sans assez d'historique, aucune exposition


@dataclass
class PortfolioResult:
    result: BacktestResult  # compatible avec `metrics.extended_metrics`
    weights: pd.DataFrame  # poids TENUS par actif
    contributions: pd.DataFrame  # contribution NETTE de chaque actif
    realised_vol: float
    target_vol: float
    desired_vol_before_scaling: pd.Series
    summary: dict


def _common_grid(datasets: dict[str, Dataset]) -> pd.DatetimeIndex:
    grid = None
    for d in datasets.values():
        grid = d.bars.index if grid is None else grid.intersection(d.bars.index)
    for k, d in datasets.items():
        outside = 1.0 - len(grid) / max(len(d.bars), 1)
        if outside > 0.01:
            raise ValueError(f"calendrier de {k} différent des autres actifs ({100 * outside:.1f} % de barres hors calendrier commun) : "
                             "la simulation jointe exige un calendrier commun (aucune barre n'est inventée)")
    return grid


def rolling_covariances(returns: pd.DataFrame, window: int, refresh: int, min_history: int) -> dict[int, np.ndarray]:
    """Covariance (Ledoit-Wolf) estimée sur les `window` rendements jusqu'à la barre t INCLUSE, ré-estimée toutes les `refresh` barres."""
    R = returns.to_numpy(float)
    out: dict[int, np.ndarray] = {}
    last = None
    for t in range(len(R)):
        if t >= min_history and ((t % refresh == 0) or last is None):
            win = R[max(0, t - window + 1): t + 1]
            win = win[np.isfinite(win).all(axis=1)]
            if len(win) >= min_history:
                last = LedoitWolf().fit(win).covariance_
        if last is not None:
            out[t] = last
    return out


def simulate_portfolio(datasets: dict[str, Dataset], signals: dict[str, pd.Series], execution: ExecutionModel | None = None, policy: PortfolioPolicy | None = None,
                       scenario: str = "base") -> PortfolioResult:
    """Simule le portefeuille. `signals[symbole][t]` = exposition SOUHAITÉE (fraction du capital) décidée à la clôture de t."""
    policy = policy or PortfolioPolicy()
    execution = execution or ExecutionModel()
    names = list(datasets)
    grid = _common_grid(datasets)
    ppy = next(iter(datasets.values())).market.periods_per_year
    close = pd.DataFrame({k: datasets[k].bars["close"].reindex(grid) for k in names})
    price = pd.DataFrame({k: datasets[k].bars[execution.price].reindex(grid) for k in names})
    lr = np.log(close).diff()
    desired = pd.DataFrame({k: signals[k].reindex(grid).fillna(0.0) for k in names})
    for k in names:
        if not datasets[k].market.allow_short:
            desired[k] = desired[k].clip(lower=0.0)
    covs = rolling_covariances(lr, policy.cov_window, policy.cov_refresh, policy.min_history)
    D = desired.to_numpy(float)
    W = np.zeros_like(D)
    vol_before = np.full(len(grid), np.nan)
    prev = np.zeros(len(names))
    for t in range(len(grid)):
        cov = covs.get(t)
        d = D[t].copy()
        if cov is None:
            target = np.zeros(len(names))
        else:
            s_p = float(np.sqrt(max(d @ cov @ d, 0.0) * ppy))
            vol_before[t] = s_p
            scale = min(1.0, policy.vol_target / s_p) if s_p > 1e-12 else 1.0
            target = d * scale
            target = np.clip(target, -policy.max_weight, policy.max_weight)
            gross = np.abs(target).sum()
            if gross > policy.max_gross:
                target *= policy.max_gross / gross
            if policy.max_net is not None and abs(target.sum()) > policy.max_net:
                target *= policy.max_net / abs(target.sum())
        step = np.where(np.abs(target - prev) > policy.no_trade_band, target, prev)  # bande de non-négociation
        if cov is None:
            step = np.zeros(len(names))
        W[t] = step
        prev = step
    weights = pd.DataFrame(W, index=grid, columns=names)
    held = weights.shift(execution.delay_bars).fillna(0.0)
    period_ret = price.shift(-1) / price - 1.0
    ok = period_ret.notna().all(axis=1)
    gross_i, trade_i, hold_i = {}, {}, {}
    for k in names:
        mk = scenario_market(datasets[k].market, scenario)
        bars = datasets[k].bars.reindex(grid)
        turn = held[k].diff().abs().fillna(held[k].abs())
        trade_i[k] = turn * mk.trade_cost_rate(bars)
        hold_i[k] = mk.holding_cost_rate(bars, held[k])
        gross_i[k] = held[k] * period_ret[k]
    gross_df, trade_df, hold_df = pd.DataFrame(gross_i), pd.DataFrame(trade_i), pd.DataFrame(hold_i)
    contrib = (gross_df - trade_df - hold_df)[ok]
    net = contrib.sum(axis=1)
    gross_total = gross_df.sum(axis=1)[ok]
    exposure = held.abs().sum(axis=1)[ok]
    turnover = held.diff().abs().fillna(held.abs()).sum(axis=1)[ok]
    trade_cost, holding = trade_df.sum(axis=1)[ok], hold_df.sum(axis=1)[ok]
    trades = extract_trades(exposure, gross_total, trade_cost, turnover, holding)
    result = BacktestResult(net, gross_total, trade_cost, holding, exposure, turnover, trades, ppy)
    realised = float(net.std(ddof=1) * np.sqrt(ppy)) if len(net) > 2 else float("nan")
    avg_w = held[ok].abs().mean()
    hhi = float(((avg_w / avg_w.sum()) ** 2).sum()) if avg_w.sum() > 0 else float("nan")
    last = lr.iloc[-min(len(lr), policy.cov_window):].corr()
    pairs = last.to_numpy()[np.triu_indices(len(names), 1)] if len(names) > 1 else np.array([])
    summary = {"assets": names, "realised_vol_ann": realised, "target_vol_ann": policy.vol_target, "gross_exposure_max": float(exposure.max()) if len(exposure) else 0.0,
               "gross_exposure_mean": float(exposure.mean()) if len(exposure) else 0.0, "max_abs_weight": float(held.abs().to_numpy().max()), "turnover_ann": float(turnover.mean() * ppy),
               "concentration_hhi_of_mean_abs_weights": hhi, "mean_pairwise_correlation_recent": float(np.nanmean(pairs)) if len(pairs) else None,
               "share_of_bars_vol_scaled_down": float(np.nanmean(vol_before[~np.isnan(vol_before)] > policy.vol_target)) if np.isfinite(vol_before).any() else None,
               "contribution_net_by_asset": {k: float(contrib[k].sum()) for k in names}, "policy": policy.__dict__.copy(), "calendar_bars": int(len(grid)),
               "convention": "poids tenus à partir de la barre de décision + délai ; covariance sur le passé jusqu'à la clôture de décision incluse"}
    return PortfolioResult(result, weights, contrib, realised, policy.vol_target, pd.Series(vol_before, index=grid), summary)


def naive_sum_of_independent_backtests(datasets: dict[str, Dataset], signals: dict[str, pd.Series], execution: ExecutionModel | None = None) -> pd.Series:
    """Ce que NE FAIT PAS ce module : additionner des backtests par actif sans risque commun. Sert à montrer l'écart (tests et documentation)."""
    from .backtest import run_backtest

    execution = execution or ExecutionModel()
    parts = [run_backtest(d.bars, signals[k], d.market, execution).net for k, d in datasets.items()]
    return pd.concat(parts, axis=1).sum(axis=1).dropna()


def equal_risk_passive(datasets: dict[str, Dataset], execution: ExecutionModel | None = None, policy: PortfolioPolicy | None = None, scenario: str = "base") -> PortfolioResult:
    """Référence passive à risque égal : poids long-seuls ∝ 1 / volatilité passée de chaque actif, mêmes contraintes et mêmes coûts."""
    policy = policy or PortfolioPolicy()
    grid = _common_grid(datasets)
    lr = np.log(pd.DataFrame({k: d.bars["close"].reindex(grid) for k, d in datasets.items()})).diff()
    vol = lr.rolling(policy.cov_window, min_periods=policy.min_history).std()
    inv = 1.0 / vol
    w = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
    return simulate_portfolio(datasets, {k: w[k] for k in datasets}, execution, policy, scenario)


def portfolio_metrics(pr: PortfolioResult, start=None, end=None) -> dict:
    """Métriques étendues du portefeuille (mêmes définitions que pour un actif) plus le résumé de risque et de concentration."""
    return {**extended_metrics(pr.result, start, end), "portfolio": pr.summary}
