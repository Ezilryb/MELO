"""Lot 3 — tests anti-fuite. Chaque test ici est visé par au moins une mutation volontaire de `tests/mutation_check.py`."""
import functools

import numpy as np

import mmlab.protocol as protocol_mod
from helpers030 import make_dataset, replace_future
from mmlab.bundle import score_bundle
from mmlab.ensemble import stacked_oof
from mmlab.labeling import PredictionContract
from mmlab.protocol import ProtocolPolicy, prepare, run_protocol
from mmlab.validation import causality_probe


@functools.lru_cache(maxsize=1)
def _strong():
    ds = make_dataset(seed=7, strength=0.5)
    c = PredictionContract("crypto", "X", horizon=5)
    return ds, c, run_protocol(ds, c, ProtocolPolicy.fast())


def test_final_test_data_cannot_influence_development_selection_or_the_frozen_model():
    """Les prix du test final sont REMPLACÉS (rendements inversés) : rien de ce qui précède ne doit changer d'un bit."""
    ds, c, base = _strong()
    assert base.bundle is not None and base.report["final_opened"], "le monde de test doit ouvrir le test final"
    t_lock = base.report["split"]["final"]["eval"]  # début de la fenêtre finale
    n = len(ds.bars)
    pos = n - ProtocolPolicy.fast().final_test_bars
    twin = run_protocol(replace_future(ds, pos, mode="reverse"), c, ProtocolPolicy.fast())
    assert twin.bundle is not None
    for name, m in base.report["development"]["candidates"].items():
        t = twin.report["development"]["candidates"][name]
        for key in ("gain_logloss", "auc", "net_sharpe", "sr_bar"):
            assert m[key] == t[key], f"{name}.{key} dépend du test final"
    assert base.report["development"]["selection"] == twin.report["development"]["selection"]
    assert base.bundle["ensemble"] == twin.bundle["ensemble"]
    for k in base.bundle["classifiers"]:
        assert base.bundle["classifiers"][k]["calibrator"].describe() == twin.bundle["classifiers"][k]["calibrator"].describe()
    assert base.bundle["train"]["data_hash"] == twin.bundle["train"]["data_hash"]
    a, b = base.frame.iloc[:pos]["p_up_calibrated"].to_numpy(), twin.frame.iloc[:pos]["p_up_calibrated"].to_numpy()
    assert np.allclose(a, b, equal_nan=True)  # le modèle figé prédit pareil sur tout le passé
    # sensibilité : le test final, lui, a bien changé (sinon la preuve ne prouverait rien)
    assert base.report["final"]["sharpe"]["sharpe"] != twin.report["final"]["sharpe"]["sharpe"]


def test_bundle_scoring_is_causal_and_independent_of_future_bars():
    ds, c, base = _strong()
    bundle, market = base.bundle, ds.market
    bad = causality_probe(lambda b: score_bundle(bundle, b, market)[["p_up", "p_up_raw", "expected_return", "q05", "q95", "es_long", "es_short", "exposure", "valid"]],
                          ds.bars, n_cuts=5, min_len=400, seed=1)
    assert bad == [], f"fuite : {bad}"


def test_the_probe_detects_a_global_normalisation_leak():
    ds, _, _ = _strong()
    bars = ds.bars

    def causal(b):
        lr = np.log(b["close"]).diff()
        return (lr - lr.expanding(60).mean()).to_frame("f")

    def leaky(b):  # normalisation sur TOUTE la série fournie : le futur contamine le passé
        lr = np.log(b["close"]).diff()
        return ((lr - lr.mean()) / lr.std()).to_frame("f")

    assert causality_probe(causal, bars, 4, 300, 0) == []
    assert causality_probe(leaky, bars, 4, 300, 0) == ["f"]


def test_contract_feature_lag_delays_every_feature_by_that_many_bars():
    ds = make_dataset(seed=5, strength=0.0, end="2016-12-31")
    p0 = prepare(ds, PredictionContract("crypto", "X", horizon=1))
    p2 = prepare(ds, PredictionContract("crypto", "X", horizon=1, feature_lag_bars=2))
    a, b = p0.X[100:-5], p2.X[102:-3]
    assert np.allclose(a, b, equal_nan=True)  # la ligne t du contrat en retard voit ce que la ligne t−2 voyait


def test_calibrator_is_fitted_on_the_calibration_window_only():
    ds, c, _ = _strong()
    seen = []
    original = protocol_mod.fit_calibrator

    def spy(p, y, method="platt", min_obs=60):
        seen.append(len(p))
        return original(p, y, method, min_obs)

    protocol_mod.fit_calibrator = spy
    try:
        res = run_protocol(ds, c, ProtocolPolicy.fast())
    finally:
        protocol_mod.fit_calibrator = original
    members = len(res.bundle["ensemble"]["members"])
    # chaque ajustement de calibrateur a vu EXACTEMENT les lignes de calibration de son pli (jamais l'entraînement)
    exp_all = sorted([f["n_cal"] for f in res.report["split"]["folds"] for _ in ProtocolPolicy.fast().models] + [res.report["split"]["final"]["n_cal"]] * members)
    assert sorted(seen) == exp_all


def test_stacking_weights_of_a_fold_use_only_earlier_folds():
    rng = np.random.default_rng(0)
    n = 1500
    fold_of = np.zeros(n, dtype=int)
    starts = {}
    for k, a in enumerate((600, 800, 1000, 1200), start=1):
        fold_of[a: a + 200] = k
        starts[k] = a
    y = (rng.random(n) < 0.5).astype(float)
    base = np.clip(0.5 + 0.1 * (2 * y - 1) * rng.random(n), 0.05, 0.95)  # un modèle informatif (sur-ajusté à y)
    noise = np.clip(0.5 + 0.05 * rng.standard_normal(n), 0.05, 0.95)
    P = {"a": np.where(fold_of > 0, base, np.nan), "b": np.where(fold_of > 0, noise, np.nan)}
    ref = stacked_oof(P, y, fold_of, starts, 2, ["a", "b"])
    y2 = y.copy()
    y2[fold_of >= 3] = 1.0 - y2[fold_of >= 3]  # on modifie les labels des plis 3 et 4
    alt = stacked_oof(P, y2, fold_of, starts, 2, ["a", "b"])
    for k in (1, 2, 3):  # les prédictions des plis 1 à 3 ne dépendent d'aucun label du pli 3 ni du pli 4
        r = np.flatnonzero(fold_of == k)
        assert np.allclose(ref["stack"][r], alt["stack"][r]), f"le pli {k} utilise des labels qui ne lui sont pas antérieurs"
    assert not np.allclose(ref["stack"][fold_of == 4], alt["stack"][fold_of == 4])  # le pli 4 apprend bien des plis 1 à 3... ici modifiés
    hist = {h["fold"]: h for h in ref["weights"]}
    assert hist[1]["n"] == 0 and hist[2]["n"] > 0  # le pli 1 n'a rien d'antérieur : poids égaux imposés
