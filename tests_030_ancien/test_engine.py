"""Tests du moteur : exécution, causalité, validation chronologique, statistiques."""
import numpy as np
import pandas as pd

from mmlab.backtest import ExecutionModel, run_backtest
from mmlab.data import SyntheticConnector, SyntheticUniverse, load_dataset
from mmlab.features import GARCH11, build_features, causality_audit
from mmlab.markets import get_market
from mmlab.models import walk_forward_predict
from mmlab.stats import (benjamini_hochberg, bootstrap_sharpe, deflated_sharpe_ratio, prob_sharpe_ratio,
                         stationary_bootstrap_indices)


def test_backtest_arithmetic_delay_and_trades():
    idx = pd.date_range("2020-01-01", periods=8, freq="D", tz="UTC")
    px = [100, 101, 102, 103, 104, 105, 106, 107.0]
    bars = pd.DataFrame({"open": px, "high": 110.0, "low": 90.0, "close": px, "volume": 1.0}, index=idx)
    mk = get_market("crypto", commission_bps=10, half_spread_bps=0, slippage_bps=0)
    res = run_backtest(bars, pd.Series([0, 1, 1, 0, 0, -1, -1, 0.0], index=idx), mk)
    assert res.held.tolist() == [0, 0, 1, 1, 0, 0, -1]  # décision en t -> position détenue pendant t+1
    exp = [0.0, 0.0, 103 / 102 - 1 - 0.001, 104 / 103 - 1, -0.001, 0.0, -(107 / 106 - 1) - 0.001]
    assert np.allclose(res.net.to_numpy(), exp)
    t = res.trades
    assert len(t) == 2 and np.isclose(t.loc[0, "cost"], 0.002) and np.isclose(t.loc[1, "cost"], 0.001)  # entrée + sortie


def test_execution_on_the_same_bar_is_refused():
    for bad in (0, -1):
        try:
            ExecutionModel(delay_bars=bad)
        except ValueError:
            continue
        raise AssertionError("delay_bars < 1 doit être refusé")


def test_causality_audit_catches_leaks():
    u = SyntheticUniverse(seed=1, start="2018-01-01", end="2021-12-31")
    ds = load_dataset(SyntheticConnector(u), get_market("crypto"), "CRYPTO_BTC")
    fn = lambda b: build_features(b, ds.market)  # noqa: E731
    assert causality_audit(fn, ds.bars) == []
    leaky = lambda b: fn(b).assign(fuite=np.log(b["close"]).diff().shift(-1))  # noqa: E731
    assert causality_audit(leaky, ds.bars) == ["fuite"]


def test_walk_forward_never_trains_on_unknown_labels():
    n, purge = 1200, 2
    X = pd.DataFrame({"a": np.random.default_rng(0).normal(size=n), "row": np.arange(n, dtype=float)})
    y = pd.Series(np.random.default_rng(1).normal(size=n))
    seen = []

    class Spy:
        def fit(self, Xtr, ytr):
            seen.append(int(Xtr[:, 1].max()))
            return self

        def predict(self, Xte):
            return np.zeros(len(Xte))

    pred, log = walk_forward_predict(X, y, Spy, train_min=500, refit_every=100, purge=purge)
    assert len(seen) == len(log) > 5
    assert all(row <= e["decision_start"] - purge for row, e in zip(seen, log))  # dernière étiquette connue
    assert pred.iloc[:500].isna().all() and pred.iloc[500:].notna().all()


def test_garch_recovers_parameters():
    rng, n = np.random.default_rng(1), 6000
    omega, alpha, beta = 2e-6, 0.08, 0.90
    h, r = omega / (1 - alpha - beta), np.empty(n)
    for t in range(n):
        r[t] = np.sqrt(h) * rng.standard_normal()
        h = omega + alpha * r[t] ** 2 + beta * h
    g = GARCH11().fit(r)
    assert abs(g.alpha - alpha) < 0.03 and abs(g.beta - beta) < 0.03
    f = g.forecast_vol(pd.Series(r))
    assert f.notna().all() and (f > 0).all()


def test_statistics_properties():
    idx = stationary_bootstrap_indices(500, 50, 10, np.random.default_rng(0))
    assert idx.shape == (50, 500) and idx.min() >= 0 and idx.max() < 500
    strong = np.random.default_rng(0).normal(0.002, 0.01, 1500)
    null = np.random.default_rng(1).normal(0.0, 0.01, 1500)
    assert bootstrap_sharpe(strong, 252, 400)["p_value"] < 0.01
    assert bootstrap_sharpe(null - null.mean() - 0.0002, 252, 400)["p_value"] > 0.5
    d = [deflated_sharpe_ratio(0.08, 1500, 0.0, 3.0, n, 0.0007) for n in (1, 10, 100)]
    assert d[0] > d[1] > d[2]  # plus d'essais => Sharpe déflaté plus faible
    assert np.isclose(prob_sharpe_ratio(0.0, 0.0, 1000), 0.5)
    p = np.array([0.001, 0.01, 0.03, 0.2, 0.5])
    adj = benjamini_hochberg(p)
    assert np.all(adj >= p) and np.all(np.diff(adj) >= 0) and np.isclose(adj[0], 0.005)
