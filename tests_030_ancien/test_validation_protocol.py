"""Lot 3 — validation scientifique : purge, embargo, réglage imbriqué, journal des essais, test final verrouillé."""
import numpy as np
import pandas as pd

from helpers030 import make_dataset
from mmlab.labeling import PredictionContract, known_at, overlapping_pairs, purge_mask
from mmlab.protocol import ProtocolPolicy, run_protocol
from mmlab.validation import (Fold, InsufficientDataError, LockedTest, LockedTestAlreadyOpened, ProtocolReuseError, ProtocolViolation, TrialLedger,
                              WalkForwardSpec, alpha_effective, check_fold_integrity, inner_splits, make_split, nested_tune, protocol_hash)


def _valid(n=3200, warmup=70):
    v = np.ones(n, dtype=bool)
    v[:warmup] = False
    return v


def test_walk_forward_folds_are_chronological_purged_and_leak_free():
    for horizon, delay in ((1, 1), (5, 1), (20, 2)):
        c = PredictionContract("equity", "X", horizon=horizon, delay_bars=delay)
        spec = WalkForwardSpec(embargo=3)
        split = make_split(_valid(), c, spec, final_test_bars=500)
        assert len(split.folds) >= 2
        prev_end = -1
        for f in (*split.folds, split.final):
            check_fold_integrity(f, c, spec.embargo)  # lève ProtocolViolation au moindre défaut
            assert f.train_rows.max() < f.cal_rows.min() <= f.cal_rows.max() < f.eval_rows.min()
            assert known_at(c, f.train_rows).max() <= f.cutoff - spec.embargo  # label connu quand le modèle est figé
            assert known_at(c, f.cal_rows).max() <= f.eval_start - spec.embargo  # label connu quand l'évaluation commence
            assert overlapping_pairs(f.train_rows, f.eval_rows, c) == 0 and overlapping_pairs(f.cal_rows, f.eval_rows, c) == 0
            assert f.eval_start >= prev_end  # fenêtres d'évaluation consécutives, sans recouvrement
            prev_end = f.eval_end
        # le développement n'utilise AUCUN prix du test final : tous ses labels sont connus avant sa première décision
        dev_rows = np.concatenate([f.eval_rows for f in split.folds])
        assert known_at(c, dev_rows).max() <= split.t_lock - 1
        assert split.dev_end + c.purge == split.t_lock


def test_missing_purge_and_future_ordering_are_detected():
    c = PredictionContract("equity", "X", horizon=5)
    bad_purge = Fold(1, np.arange(70, 1000), np.arange(1000, 1250), np.arange(1250, 1376), 1000, 1250, 1376)
    try:
        check_fold_integrity(bad_purge, c)
        raise AssertionError("purge insuffisante non détectée")
    except ProtocolViolation:
        pass
    reordered = Fold(1, np.arange(70, 900), np.arange(1300, 1500), np.arange(1000, 1100), 1000, 1000, 1100)
    try:
        check_fold_integrity(reordered, c)
        raise AssertionError("ordre non chronologique non détecté")
    except ProtocolViolation:
        pass
    assert overlapping_pairs(np.arange(0, 100), np.arange(100, 130), c) > 0
    kept = np.arange(0, 100)[purge_mask(np.arange(0, 100), 100, c)]
    assert overlapping_pairs(kept, np.arange(100, 130), c) == 0


def test_insufficient_data_raises_instead_of_forcing_a_split():
    c = PredictionContract("equity", "X", horizon=1)
    try:
        make_split(_valid(1100), c, WalkForwardSpec(), 400)
        raise AssertionError("un découpage a été forcé sur des données trop courtes")
    except InsufficientDataError as exc:
        assert "pli" in str(exc)


def test_nested_tuning_sees_only_purged_training_rows():
    c = PredictionContract("equity", "X", horizon=5)
    rows = np.arange(100, 1700)
    X = np.arange(2000, dtype=float)[:, None]
    y = (np.arange(2000) % 2).astype(float)
    seen = []

    def fit_predict(params, Xtr, ytr, Xva):
        seen.append((float(Xtr.max()), float(Xva.min()), float(Xva.max()), float(Xtr.min())))
        return np.full(len(Xva), 0.5) + params["a"] * 0.0

    best, table = nested_tune(fit_predict, [{"a": 0}, {"a": 1}], X, y, rows, c, lambda yy, pp: float(np.mean((pp - yy) ** 2)), n_splits=3)
    assert seen and best in ({"a": 0}, {"a": 1}) and len(table) == 2
    for tr_max, va_min, va_max, tr_min in seen:
        assert tr_min >= rows.min() and va_max <= rows.max()  # jamais hors de l'entraînement du pli
        assert tr_max + c.purge <= va_min  # le label de la dernière ligne d'entraînement est connu avant la première validation
    assert inner_splits(np.arange(100), c, 3) == []  # trop court : pas de réglage inventé


def test_locked_test_opens_once_and_a_changed_protocol_needs_a_new_future():
    c = PredictionContract("equity", "X", horizon=5)
    led = TrialLedger()
    ph1 = protocol_hash(c, {"v": 1}, "p1")
    lt = LockedTest(led, "X", c.hash(), ph1, "2024-01-01", "2025-12-31")
    try:  # protocole non pré-enregistré : refusé
        lt.open()
        raise AssertionError("ouverture sans pré-enregistrement")
    except ProtocolViolation:
        pass
    led.register_protocol(ph1, c.hash(), {"v": 1})
    assert lt.open()["n_overlap"] == 0
    try:
        lt.open()
        raise AssertionError("seconde consultation acceptée")
    except LockedTestAlreadyOpened:
        pass
    assert lt.open(reproduction=True)["reproduction"] is True  # rejeu d'audit : possible, signalé, non compté
    assert len(led.openings("X")) == 1
    ph2 = protocol_hash(c, {"v": 2}, "p1")  # seuil modifié après avoir vu le résultat
    led.register_protocol(ph2, c.hash(), {"v": 2})
    try:
        LockedTest(led, "X", c.hash(), ph2, "2025-06-01", "2026-06-01").open()
        raise AssertionError("fenêtre déjà consultée réutilisée avec un protocole modifié")
    except ProtocolReuseError:
        pass
    info = LockedTest(led, "X", c.hash(), ph2, "2026-01-01", "2026-11-01").open()  # nouvel avenir, jamais consulté
    assert info["n_overlap"] == 0 and len(led.openings("X")) == 2
    # même protocole répété sur des fenêtres qui se chevauchent : autorisé, mais le niveau du test est corrigé (Bonferroni)
    led2 = TrialLedger()
    led2.register_protocol(ph1, c.hash(), {"v": 1})
    assert LockedTest(led2, "X", c.hash(), ph1, "2024-01-01", "2025-12-31").open()["n_overlap"] == 0
    again = LockedTest(led2, "X", c.hash(), ph1, "2024-06-01", "2026-03-01").open()
    assert again["n_overlap"] == 1 and abs(alpha_effective(0.05, again["n_overlap"]) - 0.025) < 1e-12
    third = LockedTest(led2, "X", c.hash(), ph1, "2025-01-01", "2026-06-01").open()
    assert third["n_overlap"] == 2 and abs(alpha_effective(0.05, 2) - 0.05 / 3) < 1e-12


def test_every_trial_is_logged_including_rejected_and_counted_for_the_deflated_sharpe():
    ds = make_dataset(seed=3, strength=0.0)
    c = PredictionContract("crypto", "X", horizon=1)
    led = TrialLedger()
    pol = ProtocolPolicy.fast()
    r1 = run_protocol(ds, c, pol, led)
    cands = led.trials(c.family, "candidate")
    assert {t["name"] for t in cands} == {"logit", "et", "avg", "stack"}
    assert sum(t["status"] == "kept" for t in cands) == 1 and sum(t["status"] == "rejected" for t in cands) == 3
    assert all(t["reason"] for t in cands if t["status"] == "rejected")  # raison du rejet journalisée
    assert len(led.trials(c.family, "inner_cv")) == len(r1.report["development"]["folds"]) * len(pol.models)
    assert led.count(c.family, "candidate") == 4
    r2 = run_protocol(ds, c, ProtocolPolicy.fast(seed=1), led)  # autre protocole (graine) sur les mêmes données : les essais s'accumulent
    assert led.count(c.family, "candidate") == 8
    assert r2.report["development"]["trials_logged"] == 8
    assert len(led.sharpe_trials(c.family)) == 8


def test_short_data_yields_insufficient_evidence_and_leaves_the_final_test_unopened():
    ds = make_dataset(seed=3, strength=0.5, start="2019-01-01", end="2021-06-30")
    c = PredictionContract("crypto", "X", horizon=1)
    r = run_protocol(ds, c, ProtocolPolicy.fast())
    assert r.status == "INSUFFICIENT_EVIDENCE" and "INSUFFICIENT_DATA_FOR_SPLIT" in r.report["reasons"]
    assert r.bundle is None and r.ledger.openings("X") == []
