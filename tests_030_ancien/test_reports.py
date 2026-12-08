"""Les cinq livrables distincts et le rapport de simulation : ils doivent dire ce qui est établi ET ce qui ne l'est pas."""
import html as _html
import json
import pathlib
import tempfile

import pandas as pd

from helpers030 import make_dataset
from mmlab.labeling import PredictionContract
from mmlab.model_registry import ModelRegistry
from mmlab.monitor import health_board, reconcile
from mmlab.montecarlo import run_plan
from mmlab.predict import PredictionEngine
from mmlab.protocol import ProtocolPolicy, run_protocol
from mmlab.registry import PaperLedger
from mmlab.reports import export_predictions, monitoring_report, montecarlo_report, training_report, validation_report
from test_cycle_v3 import SPEC_FIELDS, _promoted_workspace
from test_protocol_end_to_end import _promoted


def _out():
    return pathlib.Path(tempfile.mkdtemp(prefix="mmlab_rep_"))


def test_validation_report_states_status_criteria_costs_references_power_and_limits():
    ds, res = _promoted()
    hp, jp = validation_report(res, _out())
    html = _html.unescape(hp.read_text(encoding="utf-8"))
    for needle in ("PROMOTE", "Critères préétablis", "Performance NETTE", "défavorable (×2)", "stress (×3)", "Références simples", "À risque égal", "Discrimination et calibration, SÉPARÉES",
                   "Sharpe déflaté — méthode publiée", "variante MAD", "Puissance", "Limites (non couvert)", "impact de marché", "Courbe de capital", "Passif", "Règle de tendance"):
        assert needle in html, needle
    for c in res.report["final"]["criteria"]:
        assert c["label"].split(" :")[0][:25] in html or c["id"]
    s = json.loads(jp.read_text(encoding="utf-8"))
    assert s["status"] == "PROMOTE" and len(s["criteria"]) == 12 and s["final"]["power"]["mde_sharpe_annual"] > 0 and s["protocol_hash"] == res.report["protocol_hash"]
    assert s["environment"]["scikit_learn"] and s["environment"]["code_fingerprint"] and s["not_covered"]


def test_validation_report_says_when_the_final_test_was_not_opened():
    res = run_protocol(make_dataset(seed=21, strength=0.0), PredictionContract("crypto", "X", horizon=1), ProtocolPolicy.fast())
    hp, jp = validation_report(res, _out())
    html = _html.unescape(hp.read_text(encoding="utf-8"))
    assert "INSUFFICIENT_EVIDENCE" in html and "n'a pas été ouvert" in html and "reste disponible" in html
    assert json.loads(jp.read_text(encoding="utf-8"))["final_test_opened"] is False


def test_training_report_documents_windows_candidates_the_three_weight_systems_and_reproducibility():
    ds, res = _promoted()
    hp, jp = training_report(res, _out())
    html = _html.unescape(hp.read_text(encoding="utf-8"))
    for needle in ("Contrat de prédiction", "Fenêtres chronologiques", "Comparaison des candidats", "Gain de log-loss", "Paramètres appris", "Poids des VARIABLES", "Poids des MODÈLES",
                   "Poids des ACTIFS", "Non applicable", "Essais, multiplicité et reproductibilité", res.report["protocol_hash"], "Rien ici n'est une preuve d'avantage", "aucun prix de cette période"):
        assert needle in html, needle
    d = json.loads(jp.read_text(encoding="utf-8"))
    assert d["environment"]["numpy"] and d["policy"]["seed"] == 0 and len(d["split"]["folds"]) >= 2 and "candidates" in d["development"]


def test_predictions_export_and_monitoring_report_cover_issued_resolved_pending_and_state():
    ds, root, key, out, pled = _promoted_workspace()
    n = len(ds.bars)
    tmp = _out()
    with ModelRegistry(root / "registry", readonly=True) as ro, PaperLedger(tmp / "paper.sqlite") as led:
        eng = PredictionEngine(ro, led)
        for pos in (n - 7, n - 6, n - 2):
            eng.predict(ds, key, asof=ds.bars.index[pos])
        reconcile(led, ds, key)
        csv = export_predictions(led, key, tmp / "predictions.csv")
        df = pd.read_csv(csv)
        assert len(df) == 3 and not (set(SPEC_FIELDS) - set(df.columns) - {"expected_return_interval"}) and {"return_q05", "return_q95"} <= set(df.columns)
        assert df["outcome_brier"].notna().sum() == 2 and df["outcome_brier"].isna().sum() == 1  # deux résolues, une en attente
        board = health_board(ro, led, ds, key)
        hp, jp = monitoring_report(board, tmp)
        html = _html.unescape(hp.read_text(encoding="utf-8"))
        for needle in ("champion confirmé", "Émises", "Résolues", "En attente", "Manquantes", "Empreinte de l'artefact", "Dérives", "Alertes et recommandation", "limite d'INFORMATION"):
            assert needle in html, needle
        assert board["predictions"] == {"issued": 3, "resolved": 2, "resolvable_now": 0, "pending": 1, "missing": 0}
        assert json.loads(jp.read_text(encoding="utf-8"))["board"]["champion"]["version_id"] == out["version_id"]


def test_montecarlo_report_is_built_from_the_recorded_worlds_with_exact_intervals():
    tmp = _out()
    summary = run_plan({"null": 3, "strong": 2}, tmp, verbose=False)
    p = montecarlo_report(summary, tmp)
    html = _html.unescape(p.read_text(encoding="utf-8"))
    for needle in ("SYNTHÉTIQUES", "Fausses promotions", "IC 95 % exact", "Justification du nombre de mondes", "Détection d'un avantage réel", "Lecture honnête", "Ce que ce rapport ne dit pas", "aucune sélection de graine"):
        assert needle in html, needle
    assert summary["scenarios"]["null"]["n_worlds"] == 3 and summary["seed0"] == 1000 and (tmp / "summary.json").exists()
