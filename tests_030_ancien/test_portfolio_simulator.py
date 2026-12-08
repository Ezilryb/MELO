"""Lot 5 — simulation de portefeuille JOINTE : un capital, une covariance du passé seul, des contraintes de risque, des coûts de rebalancement."""
import dataclasses

import numpy as np
import pandas as pd

from helpers030 import make_dataset, replace_future
from mmlab.backtest import ExecutionModel
from mmlab.portfolio_simulator import (PortfolioPolicy, equal_risk_passive, naive_sum_of_independent_backtests, portfolio_metrics, rolling_covariances, simulate_portfolio)

END = "2016-12-31"


def _assets():
    a = make_dataset(seed=3, strength=0.0, end=END)
    c = make_dataset(seed=4, strength=0.0, end=END)
    return a, c


def _constant(ds, x):
    return pd.Series(x, index=ds.bars.index)


def _splice(donor_a, base_c, pos):
    """Actif dont les rendements sont ceux de `base_c` avant `pos` et CEUX DE `donor_a` ensuite : un pic de corrélation."""
    lr_c = np.log(base_c.bars["close"]).diff().fillna(0.0).to_numpy()
    lr_a = np.log(donor_a.bars["close"]).diff().fillna(0.0).to_numpy()
    lr = np.where(np.arange(len(lr_c)) >= pos, lr_a, lr_c)
    new_close = base_c.bars["close"].iloc[0] * np.exp(np.cumsum(lr))
    ratio = new_close / base_c.bars["close"].to_numpy()
    bars = base_c.bars.copy()
    for col in ("open", "high", "low", "close"):
        bars[col] = bars[col].to_numpy() * ratio
    return dataclasses.replace(base_c, bars=bars)


def test_joint_simulation_respects_the_risk_budget_that_a_sum_of_independent_backtests_ignores():
    a, _ = _assets()
    ds = {"A": a, "B": a}  # deux actifs de corrélation 1 : le même risque deux fois
    sig = {"A": _constant(a, 0.5), "B": _constant(a, 0.5)}
    pol = PortfolioPolicy(vol_target=0.10, no_trade_band=0.0)
    joint = simulate_portfolio(ds, sig, policy=pol)
    naive = naive_sum_of_independent_backtests(ds, sig)
    ppy = a.market.periods_per_year
    naive_vol = float(naive.std(ddof=1) * np.sqrt(ppy))
    assert 0.06 < joint.realised_vol < 0.16  # le portefeuille tient sa cible de volatilité
    assert naive_vol > 3.0 * joint.realised_vol  # la somme des backtests, elle, ignore que les deux actifs sont le même risque
    assert joint.summary["share_of_bars_vol_scaled_down"] > 0.9  # l'exposition souhaitée dépassait presque toujours le budget de risque


def test_no_leverage_and_per_asset_caps_hold_even_for_extreme_desired_exposures():
    a, c = _assets()
    ds = {"A": a, "C": c}
    big = {"A": _constant(a, 3.0), "C": _constant(c, -3.0)}
    for scale_vol in (0.10, 5.0):  # même avec une cible de volatilité absurde, les plafonds tiennent
        r = simulate_portfolio(ds, big, policy=PortfolioPolicy(vol_target=scale_vol, max_gross=1.0, max_weight=0.5, no_trade_band=0.0))
        assert r.result.held.max() <= 1.0 + 1e-9 and r.summary["max_abs_weight"] <= 0.5 + 1e-9
        assert (r.weights.abs().sum(axis=1) <= 1.0 + 1e-9).all()


def test_a_correlation_spike_reduces_exposure_instead_of_silently_doubling_the_risk():
    a, c0 = _assets()
    pos = len(a.bars) // 2
    c = _splice(a, c0, pos)  # avant : indépendants ; après : c suit a exactement
    ds = {"A": a, "C": c}
    r = simulate_portfolio(ds, {"A": _constant(a, 0.5), "C": _constant(c, 0.5)}, policy=PortfolioPolicy(vol_target=0.10, no_trade_band=0.0, cov_window=60, cov_refresh=1))
    gross = r.weights.abs().sum(axis=1)
    before, after = gross.iloc[pos // 2: pos - 5].mean(), gross.iloc[pos + 90:].mean()
    assert after < 0.8 * before  # une fois les deux actifs devenus un seul risque, le portefeuille se réduit
    net = r.result.net
    post = net[net.index >= a.bars.index[pos + 90]]
    assert post.std(ddof=1) * np.sqrt(a.market.periods_per_year) < 0.20  # et sa volatilité reste voisine de la cible


def test_rebalancing_costs_scale_with_weight_changes_and_the_no_trade_band_reduces_them():
    a, c = _assets()
    ds = {"A": a, "C": c}
    rng = np.random.default_rng(0)
    noisy = {k: pd.Series(0.25 + 0.15 * rng.standard_normal(len(d.bars)), index=d.bars.index) for k, d in ds.items()}
    wide = simulate_portfolio(ds, noisy, policy=PortfolioPolicy(no_trade_band=0.15))
    none = simulate_portfolio(ds, noisy, policy=PortfolioPolicy(no_trade_band=0.0))
    assert wide.summary["turnover_ann"] < 0.6 * none.summary["turnover_ann"]
    assert wide.result.trade_cost.sum() < none.result.trade_cost.sum() and none.result.trade_cost.sum() > 0
    stress = simulate_portfolio(ds, noisy, policy=PortfolioPolicy(no_trade_band=0.0), scenario="stress")
    assert stress.result.trade_cost.sum() > 2.5 * none.result.trade_cost.sum()  # scénario de coûts ×3 + glissement
    assert (none.result.gross - none.result.trade_cost - none.result.holding_cost).sub(none.result.net).abs().max() < 1e-12  # comptabilité cohérente


def test_covariance_and_weights_use_only_the_past():
    a, c = _assets()
    pos = int(len(a.bars) * 0.7)
    sig = {"A": _constant(a, 0.5), "C": _constant(c, -0.5)}
    base = simulate_portfolio({"A": a, "C": c}, sig, policy=PortfolioPolicy(no_trade_band=0.0))
    a2, c2 = replace_future(a, pos, mode="reverse"), replace_future(c, pos, mode="reverse")
    alt = simulate_portfolio({"A": a2, "C": c2}, {"A": _constant(a2, 0.5), "C": _constant(c2, -0.5)}, policy=PortfolioPolicy(no_trade_band=0.0))
    assert np.allclose(base.weights.iloc[:pos].to_numpy(), alt.weights.iloc[:pos].to_numpy())  # le futur ne change aucun poids passé
    assert not np.allclose(base.weights.iloc[pos + 60:].to_numpy(), alt.weights.iloc[pos + 60:].to_numpy())  # sensibilité : après, la covariance a changé
    covs = rolling_covariances(np.log(pd.DataFrame({"A": a.bars["close"], "C": c.bars["close"]})).diff(), 120, 5, 60)
    assert min(covs) >= 60 and all(m.shape == (2, 2) and np.all(np.linalg.eigvalsh(m) > 0) for m in covs.values())  # définie positive (rétrécissement)


def test_assets_on_different_calendars_are_refused_not_papered_over():
    eq = make_dataset(seed=3, strength=0.0, market="equity", end="2014-12-31")
    cr = make_dataset(seed=3, strength=0.0, market="crypto", end="2014-12-31")
    try:
        simulate_portfolio({"EQ": eq, "CR": cr}, {"EQ": _constant(eq, 0.3), "CR": _constant(cr, 0.3)})
        raise AssertionError("calendriers différents acceptés")
    except ValueError as exc:
        assert "calendrier" in str(exc) and "aucune barre n'est inventée" in str(exc)


def test_portfolio_metrics_and_the_equal_risk_passive_reference():
    a, c = _assets()
    ds = {"A": a, "C": c}
    sig = {"A": _constant(a, 0.4), "C": _constant(c, 0.4)}
    r = simulate_portfolio(ds, sig)
    m = portfolio_metrics(r)
    for key in ("sharpe", "max_dd", "es_5pct", "exposure_mean", "turnover_ann", "costs_paid_total", "portfolio"):
        assert key in m, key
    s = m["portfolio"]
    assert set(s["contribution_net_by_asset"]) == {"A", "C"} and 0 < s["concentration_hhi_of_mean_abs_weights"] <= 1 and s["policy"]["max_gross"] == 1.0
    ref = equal_risk_passive(ds)
    assert ref.summary["gross_exposure_max"] <= 1.0 + 1e-9 and ref.weights.min().min() >= -1e-12  # passif : long seul, sans levier
