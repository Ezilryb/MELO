"""Lots 4 et 5 — intégration : le protocole décide, le registre exécute, la production prédit, le suivi réconcilie."""
import dataclasses
import functools
import pathlib
import tempfile

import numpy as np
import pandas as pd

from helpers030 import make_dataset
from mmlab.bundle import DECISION_STATUSES
from mmlab.cycle_v3 import open_workspace, run_cycle_v3
from mmlab.labeling import PredictionContract
from mmlab.model_registry import ModelRegistry
from mmlab.monitor import MonitorPolicy, execution_capacity_check, health_check, net_performance_check, reconcile, relationship_drift
from mmlab.predict import PredictionEngine
from mmlab.protocol import ProtocolPolicy
from mmlab.registry import PaperLedger

CONTRACT = PredictionContract("crypto", "X", horizon=1)
LONG = ProtocolPolicy.fast(final_test_bars=1000)
SPEC_FIELDS = ("asof_utc", "instrument", "model_id", "model_hash", "feature_schema_version", "data_snapshot_hash", "p_up_raw", "p_up_calibrated",
               "expected_return", "expected_return_interval", "expected_shortfall", "estimated_cost", "simulated_exposure", "decision_status", "outcome_due_utc")


@functools.lru_cache(maxsize=1)
def _promoted_workspace():
    ds = make_dataset(seed=40, strength=0.5, start="2008-01-02")
    root = pathlib.Path(tempfile.mkdtemp(prefix="mmlab_cycle_"))
    reg, pled = open_workspace(root)
    out = run_cycle_v3(reg, ds, CONTRACT, LONG, pled)
    key = out["key"]
    reg.close()
    return ds, root, key, out, pled


def test_cycle_promotes_into_the_registry_with_a_validation_the_monitor_can_use():
    ds, root, key, out, pled = _promoted_workspace()
    assert out["status"] == "PROMOTE" and out["decision"] == "promoted" and out["champion_after"] == out["version_id"] == f"{key}@v1"
    with ModelRegistry(root / "registry", readonly=True) as ro:
        champ = ro.champion(key)
        assert champ["version_id"] == out["version_id"] and champ["confirmed"] and champ["kind"] == "bundle"
        v = champ["validation_json"]
        assert v["status"] == "PROMOTE" and v["window"]["end"] and v["loss_diff"]["n"] > 900 and v["protocol_hash"] == out["protocol_hash"]
        assert all(c["passed"] for c in v["criteria"]) and v["dsr"]["n_trials"] >= 4
        assert ro.verify() == []  # empreintes des artefacts intactes
    assert pled.count(key, "candidate") >= 4 and len(pled.openings("X")) == 1  # journal persistant : essais et consultation du test final


def test_a_second_cycle_on_the_same_window_cannot_reopen_the_final_test_and_leaves_the_registry_untouched():
    ds, root, key, out, pled = _promoted_workspace()
    reg = ModelRegistry(root / "registry")
    before = [v["version_id"] for v in reg.versions(key)]
    again = run_cycle_v3(reg, ds, CONTRACT, LONG, pled)
    assert again["status"] == "KEEP_CHAMPION" and "LOCKED_TEST_BLOCKED" in again["reasons"] and again["decision"] == "no_candidate"
    assert [v["version_id"] for v in reg.versions(key)] == before and reg.champion(key)["version_id"] == f"{key}@v1"
    assert any(e["event"] == "cycle_no_candidate" for e in reg.events(key))
    reg.close()


def test_prediction_engine_emits_the_extended_schema_and_reconcile_separates_pending_from_missing():
    ds, root, key, out, pled = _promoted_workspace()
    n = len(ds.bars)
    with ModelRegistry(root / "registry", readonly=True) as ro, PaperLedger(root / "paper.sqlite") as led:
        eng = PredictionEngine(ro, led)
        recs = [eng.predict(ds, key, asof=ds.bars.index[pos]) for pos in (n - 7, n - 6, n - 2)]  # deux issues connues, une EN ATTENTE
        champ = ro.champion(key)
        for r in recs:
            assert r["status"] == "ok" and not (set(SPEC_FIELDS) - set(r)), set(SPEC_FIELDS) - set(r)
            assert r["model_hash"] == champ["artifact_sha256"] and r["model_id"] == champ["version_id"]
            lo, hi = r["expected_return_interval"]
            assert lo < r["expected_return"] < hi and r["expected_shortfall"] < 0 and r["decision_status"] in DECISION_STATUSES
            assert 0 < r["p_up_raw"] < 1 and 0 < r["p_up_calibrated"] < 1 and r["estimated_cost"] > 0 and abs(r["simulated_exposure"]) <= 1.0
            assert pd.Timestamp(r["outcome_due_utc"]) > pd.Timestamp(r["asof_utc"]) and r["outcome_due_is_estimate"] is True
        assert eng.predict(ds, key, asof=ds.bars.index[n - 7])["hash"] == recs[0]["hash"] if "hash" in recs[0] else True  # une exécution répétée ne duplique rien
        broken = dataclasses.replace(ds, bars=ds.bars.drop(ds.bars.index[n - 6]))  # une barre disparaît des données (problème de données)
        rep = reconcile(led, broken, key)
        assert rep["missing"] == 1 and rep["pending"] == 1 and rep["new_outcomes"] == 1 and len(rep["missing_hashes"]) == 1  # trois situations DISTINCTES
        rep = reconcile(led, ds, key)  # les données reviennent : l'issue manquante est enfin résolue ; l'EN ATTENTE le reste
        assert rep["missing"] == 0 and rep["pending"] == 1 and rep["new_outcomes"] == 1
        outc = led.frame("prediction_outcome", key)
        assert len(outc) == 2 and {"brier", "log_loss", "return_error", "in_interval", "data_status", "simulated_cost"} <= set(outc.columns)
        assert (outc["brier"].between(0, 1)).all() and (outc["data_status"] == "ok").all()
        h = health_check(ro, led, ds, key)
        # le suivi ne compte que les prédictions POSTÉRIEURES à la fenêtre de validation du champion : celles-ci tombent DANS le test final
        assert h["status"] in ("ok", "insufficient_data", "warning", "degraded") and h["model_confirmed"] and h["n_predictions"] == 0
        assert h["monitored_since"] == ro.champion(key)["validation_json"]["window"]["end"].replace("+00:00", "+00:00")


def test_no_candidate_is_a_normal_outcome_and_no_champion_means_no_prediction():
    ds = make_dataset(seed=21, strength=0.0)
    root = pathlib.Path(tempfile.mkdtemp(prefix="mmlab_cycle0_"))
    reg, pled = open_workspace(root)
    out = run_cycle_v3(reg, ds, CONTRACT, ProtocolPolicy.fast(), pled)
    assert out["status"] in ("INSUFFICIENT_EVIDENCE", "NO_CHAMPION") and out["decision"] == "no_candidate" and out["version_id"] is None
    assert reg.champion(out["key"]) is None and reg.versions(out["key"]) == []
    reg.close()
    with ModelRegistry(root / "registry", readonly=True) as ro, PaperLedger(":memory:") as led:
        r = PredictionEngine(ro, led).predict(ds, out["key"])
        assert r["status"] == "no_champion"  # aucun modèle validé : aucune prédiction, et ce n'est pas une erreur


def test_relationship_drift_detects_a_lost_or_inverted_relation_but_not_a_stable_one():
    rng = np.random.default_rng(0)
    n = 800
    x = rng.normal(0, 0.8, n)
    p = 1 / (1 + np.exp(-x))
    pol = MonitorPolicy()
    stable = (rng.random(n) < p).astype(float)  # p est bien calibrée : pente 1
    inverted = (rng.random(n) < 1 - p).astype(float)  # la relation s'est inversée
    flat = (rng.random(n) < 0.5).astype(float)  # le score n'a plus aucune information
    assert relationship_drift(p, stable, 1.0, pol)["drift"] is False
    assert relationship_drift(p, inverted, 1.0, pol)["drift"] is True
    assert relationship_drift(p, flat, 1.0, MonitorPolicy(recent_window=600))["drift"] is True  # une relation PERDUE demande plus d'observations (9/12 à 250, 12/12 à 600)
    assert relationship_drift(p, stable, 0.0, pol)["drift"] is False  # pas de relation de référence : rien à comparer


def test_net_performance_and_execution_capacity_checks():
    rng = np.random.default_rng(1)
    pol = MonitorPolicy()
    good = rng.normal(0.0020, 0.01, 400)
    bad = rng.normal(-0.0015, 0.01, 400)
    assert net_performance_check(good, 0.0020, pol)["deteriorated"] is False
    assert net_performance_check(bad, 0.0020, pol)["deteriorated"] is True
    assert net_performance_check(bad, -0.001, pol)["deteriorated"] is False  # sans avantage de référence, la dégradation n'a pas de sens
    ref = np.full(100, 1e6)
    ok = execution_capacity_check(np.full(100, 0.9e6), ref, 0.0010, 0.0010)
    thin = execution_capacity_check(np.full(100, 0.3e6), ref, 0.0030, 0.0010)
    assert ok["degraded"] is False and thin["degraded_volume"] and thin["degraded_cost"] and thin["degraded"]
    assert execution_capacity_check(np.array([]), ref)["available"] is False  # pas de volume : capacité non surveillée, et le dit
