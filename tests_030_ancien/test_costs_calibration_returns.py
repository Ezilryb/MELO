"""Lots 4 et 5 — calibration, distribution des rendements, exposition long/court/à plat, scénarios de coûts, importance."""
import numpy as np
import pandas as pd

from helpers030 import make_dataset
from mmlab.backtest import ExecutionModel, run_backtest
from mmlab.calibration import calibration_report, expected_calibration_error, fit_calibrator, reliability_table, roc_auc
from mmlab.cost_models import SCENARIOS, capacity_estimate, estimated_costs, scenario_market
from mmlab.feature_engineering import feature_columns, make_features, make_labels, valid_rows
from mmlab.importance import importance_stability, permutation_importance
from mmlab.labeling import PredictionContract
from mmlab.markets import get_market
from mmlab.metrics import equal_risk_comparison, extended_metrics
from mmlab.return_models import (ExposurePolicy, MixtureReturn, UncondReturn, asymmetry_report, evaluate_return_distribution, simulate_exposure)


def _weak_signal_world(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    p_true = 0.5 + 0.05 * np.tanh(rng.standard_normal(n))
    y = (rng.random(n) < p_true).astype(float)
    p_raw = np.clip(0.5 + 3.0 * (p_true - 0.5) + 0.02 * rng.standard_normal(n), 0.01, 0.99)  # modèle SUR-CONFIANT : bon classement, probabilités exagérées
    return p_true, y, p_raw


def test_calibration_repairs_probabilities_without_changing_the_ranking():
    """Sur plusieurs tirages (une pente estimée sur une fenêtre courte est bruitée) : sur-confiance corrigée, classement intact."""
    rows = []
    for seed in range(5):
        _, y, p_raw = _weak_signal_world(n=9000, seed=seed)
        n_cal = 3000
        bench = np.full(len(y) - n_cal, y.mean())
        cal, warns = fit_calibrator(p_raw[:n_cal], y[:n_cal])  # ajusté sur une fenêtre DISTINCTE de l'évaluation
        assert not warns
        p_cal = cal.predict(p_raw[n_cal:])
        raw = calibration_report(p_raw[n_cal:], y[n_cal:], bench, slope_boot=0)
        fixed = calibration_report(p_cal, y[n_cal:], bench, slope_boot=0)
        assert abs(raw["discrimination"]["roc_auc"] - fixed["discrimination"]["roc_auc"]) < 1e-12  # transformation monotone : l'AUC ne bouge pas
        rows.append([raw["calibration"]["slope"]["slope"], fixed["calibration"]["slope"]["slope"], raw["calibration"]["ece"], fixed["calibration"]["ece"],
                     raw["calibration"]["brier_skill"], fixed["calibration"]["brier_skill"]])
    a = np.array(rows).mean(axis=0)
    assert a[0] < 0.45  # modèle brut : sur-confiant (pente << 1)
    assert 0.7 < a[1] < 1.4  # après calibration : pente voisine de 1
    assert a[3] < 0.5 * a[2]  # l'erreur de calibration est au moins divisée par deux
    assert a[4] < -0.005 and a[5] > -0.002  # le brut est pire que la fréquence de base ; le calibré ne l'est plus


def test_a_high_auc_does_not_prove_good_probabilities():
    rng = np.random.default_rng(1)
    y = (rng.random(3000) < 0.5).astype(float)
    p = np.where(y == 1, 0.99, 0.01)  # classement parfait...
    flip = rng.random(3000) < 0.30  # ...mais 30 % de mauvaises réponses avec une confiance extrême
    p = np.where(flip, 1.0 - p, p)
    rep = calibration_report(p, y, np.full(3000, 0.5))
    assert rep["discrimination"]["roc_auc"] > 0.65
    assert rep["calibration"]["log_loss_gain"] < 0 and rep["calibration"]["p_worse"] < 0.01  # pire que la fréquence connue


def test_reliability_bins_report_their_counts_and_flag_thin_ones():
    rng = np.random.default_rng(2)
    p = rng.random(200)
    table = reliability_table(p, (rng.random(200) < p).astype(float), n_bins=10, min_per_bin=30)
    assert [t["n"] for t in table] == [20] * 10 and not any(t["reliable"] for t in table)
    assert np.isnan(expected_calibration_error(table)[0])  # aucune tranche fiable : pas de chiffre trompeur
    rep = calibration_report(p, (rng.random(200) < p).astype(float), np.full(200, 0.5), min_per_bin=30)
    assert rep["warnings"]


def test_calibrator_falls_back_to_identity_when_the_window_is_too_short():
    cal, warns = fit_calibrator(np.array([0.4, 0.6, 0.5]), np.array([0.0, 1.0, 1.0]))
    assert cal.method == "identity" and warns
    cal, warns = fit_calibrator(np.random.default_rng(0).random(500), np.random.default_rng(1).integers(0, 2, 500).astype(float), "isotonic")
    assert cal.method == "platt" and any("isotonique refusé" in w for w in warns)  # l'isotonique sur-ajuste en dessous de 2000 observations


def _signal_arrays():
    ds = make_dataset(seed=11, strength=0.3, end="2020-12-31")
    mk = ds.market
    feats = make_features(ds.bars, mk)
    cols = feature_columns(feats)
    c = PredictionContract("crypto", "X", horizon=1)
    lab = make_labels(ds.bars, c.label_spec(), feats["vol_ewma"])
    X = feats[cols].to_numpy(float)
    ok = valid_rows(feats[cols]) & lab["z"].notna().to_numpy() & np.isfinite(lab["z"].to_numpy(float))
    rows = np.flatnonzero(ok)
    cut = int(len(rows) * 0.6)
    return ds, X, lab["z"].to_numpy(float), lab["up"].to_numpy(float), feats["vol_ewma"].to_numpy(float), rows[: cut - 3], rows[cut:], cols


def test_return_distribution_has_honest_coverage_and_beats_the_unconditional_reference():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ds, X, z, y, vol, tr, te, cols = _signal_arrays()
    p = make_pipeline(StandardScaler(), LogisticRegression(C=0.05)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    base = UncondReturn().fit(X[tr], z[tr]).predict(X[te])
    d = MixtureReturn().fit(X[tr], z[tr]).predict(X[te], p)
    ev = evaluate_return_distribution(d, z[te], base)
    assert 0.85 < ev["coverage_90"] < 0.95  # intervalle nominal 90 % : couverture honnête
    assert ev["pinball_skill_mean"] > 0 and ev["p_pinball_better"] < 0.05 and ev["ic_spearman"] > 0.05
    assert abs(d["mean"] - (p * d["g"] - (1 - p) * d["l"])).max() < 1e-9  # E = p·G − (1−p)·L, avec G et L conditionnels
    assert all(d["q"][0.05] < d["q"][0.5] + 1e-12) and all(d["q"][0.5] < d["q"][0.95] + 1e-12)


def test_short_side_uses_the_upper_tail_and_is_not_the_mirror_of_the_long_side():
    n = 4
    dist = {"mean": np.full(n, -0.2), "q": {0.05: np.full(n, -2.0), 0.5: np.full(n, 0.0), 0.95: np.full(n, 3.0)},
            "es_low": np.full(n, -2.5), "es_up": np.full(n, 4.0), "g": np.full(n, 1.0), "l": np.full(n, 1.0)}
    vol = np.full(n, 0.02)
    ex = simulate_exposure(dist, vol, np.full(n, 0.0005), np.full(n, 0.0005), 365, ExposurePolicy())
    assert np.allclose(ex["long"]["es"], -2.5 * 0.02) and np.allclose(ex["short"]["es"], -4.0 * 0.02)  # queue haute pour un vendeur
    assert ex["short"]["es"][0] < ex["long"]["es"][0]  # ici le vendeur risque PLUS : ES courte ≠ −ES longue
    assert asymmetry_report(dist)["ratio_short_over_long"] == 4.0 / 2.5


def test_exposure_respects_costs_a_risk_budget_and_never_levers_up():
    n = 6
    base = {"q": {0.05: np.full(n, -1.5), 0.5: np.full(n, 0.0), 0.95: np.full(n, 1.5)}, "es_low": np.full(n, -2.0), "es_up": np.full(n, 2.0),
            "g": np.full(n, 1.0), "l": np.full(n, 1.0)}
    vol, ppy = np.full(n, 0.01), 252
    pol = ExposurePolicy(thr_mult=1.0, vol_target=0.10, max_leverage=1.0, es_budget=0.02)
    cheap = simulate_exposure({**base, "mean": np.full(n, 0.5)}, vol, np.full(n, 0.0010), np.full(n, 0.0010), ppy, pol)  # espérance 0,5 % > coût 0,1 %
    pricey = simulate_exposure({**base, "mean": np.full(n, 0.5)}, vol, np.full(n, 0.0100), np.full(n, 0.0100), ppy, pol)  # coût 1 % > espérance
    assert (cheap["side"] == 1).all() and (pricey["side"] == 0).all()  # le coût fait taire le signal
    assert (pricey["status"] == "FLAT_NO_EDGE_AFTER_COSTS").all()
    assert np.abs(cheap["exposure"]).max() <= 1.0 + 1e-12  # aucun levier
    risky = simulate_exposure({**base, "mean": np.full(n, 0.5), "es_low": np.full(n, -10.0)}, vol, np.full(n, 0.0010), np.full(n, 0.0010), ppy, pol)
    assert (risky["size"] <= 0.02 / (10.0 * 0.01) + 1e-12).all() and (risky["status"] == "SIMULATED_LONG_RISK_CAPPED").all()  # budget d'ES
    lowvol = simulate_exposure({**base, "mean": np.full(n, 0.5)}, np.full(n, 0.0005), np.full(n, 0.00001), np.full(n, 0.00001), ppy, pol)  # vol. 0,05 % : 10 %/vol ≈ 12× sans plafond
    assert (lowvol["side"] == 1).all() and np.abs(lowvol["exposure"]).max() <= 1.0 + 1e-12  # le plafond de levier tient même quand la cible de volatilité l'ignorerait
    short_only = simulate_exposure({**base, "mean": np.full(n, -0.5)}, vol, np.full(n, 0.0010), np.full(n, 0.0010), ppy, pol, allow_short=False)
    assert (short_only["side"] == 0).all()  # marché sans vente à découvert : jamais de position courte


def test_cost_scenarios_are_monotone_and_only_amplify_costs_never_income():
    ds = make_dataset(seed=4, strength=0.0, end="2015-12-31")
    bars, mk = ds.bars, ds.market
    rng = np.random.default_rng(0)
    tgt = pd.Series(rng.choice([-1.0, 0.0, 1.0], len(bars)), index=bars.index)  # une stratégie qui négocie beaucoup
    exe = ExecutionModel("open", 1)
    sh = {k: run_backtest(bars, tgt, scenario_market(mk, k), exe).net.sum() for k in ("base", "adverse", "stress")}
    assert sh["base"] > sh["adverse"] > sh["stress"]
    assert scenario_market(mk, "base") is mk
    one = pd.Series(1.0, index=bars.index)
    lng, sht = estimated_costs(bars, mk, 1, "base"), estimated_costs(bars, mk, 1, "stress")
    assert (sht[0] > lng[0]).all() and (sht[1] > lng[1]).all()
    fx = get_market("fx")
    assert SCENARIOS["stress"].trade_mult > SCENARIOS["adverse"].trade_mult > SCENARIOS["base"].trade_mult == 1.0
    assert fx is not None


def test_capacity_is_estimated_only_when_volume_exists():
    ds = make_dataset(seed=4, strength=0.0, end="2014-12-31")
    with_vol = capacity_estimate(ds.bars, aum=1e6)
    no_vol = capacity_estimate(ds.bars.drop(columns=["volume"]), aum=1e6)
    assert with_vol["available"] and "impact" in with_vol["note"]
    assert not no_vol["available"] and "non modélisée" in no_vol["note"]


def test_extended_metrics_report_risk_exposure_costs_and_equal_risk_comparison():
    ds = make_dataset(seed=9, strength=0.4, end="2016-12-31")
    bars, mk = ds.bars, ds.market
    tgt = np.sign(np.log(bars["close"]).diff(5)).fillna(0.0)
    res = run_backtest(bars, tgt, mk, ExecutionModel("open", 1))
    m = extended_metrics(res)
    for key in ("sharpe", "max_dd", "es_5pct", "exposure_mean", "exposure_max", "turnover_ann", "costs_paid_total", "concentration_top5pct_periods",
                "share_negative_months", "subperiods", "n_eff", "skew", "kurtosis"):
        assert key in m, key
    assert m["es_5pct"] < 0 and m["costs_paid_total"] > 0 and 0 < m["exposure_mean"] <= 1.0
    passive = run_backtest(bars, pd.Series(1.0, index=bars.index), mk, ExecutionModel("open", 1)).net
    eq = equal_risk_comparison(res.net, passive, mk.periods_per_year)
    assert abs(eq["strategy"]["ann_vol"] - eq["passive_equal_vol"]["ann_vol"]) < 1e-9  # même volatilité réalisée : comparaison à risque égal


def test_permutation_importance_finds_the_feature_that_matters_and_stability_rewards_consistency():
    rng = np.random.default_rng(0)
    n = 1500
    X = rng.standard_normal((n, 3))
    y = (X[:, 0] + 0.3 * rng.standard_normal(n) > 0).astype(float)
    from sklearn.linear_model import LogisticRegression

    est = LogisticRegression().fit(X[:1000], y[:1000])
    imp = permutation_importance(lambda A: est.predict_proba(A)[:, 1], X[1000:], y[1000:], ["signal", "bruit1", "bruit2"], 5, 0)
    assert imp["signal"] > 10 * max(abs(imp["bruit1"]), abs(imp["bruit2"]))
    folds = [{"signal": 0.1 + 0.01 * k, "bruit1": (-1) ** k * 0.01, "bruit2": 0.001 * (-1) ** (k + 1)} for k in range(5)]
    st = importance_stability(folds)
    assert st["consistently_useful"] == ["signal"] and st["features"][0]["feature"] == "signal"


def test_roc_auc_matches_the_rank_definition():
    y = np.array([0, 0, 1, 1, 1.0])
    assert roc_auc(np.array([0.1, 0.4, 0.35, 0.8, 0.9]), y) == 5 / 6
