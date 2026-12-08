"""Cycle de réentraînement 0.3.0 : le protocole décide, le registre exécute.

    1. le champion en place (s'il existe, schéma 2) est re-validé sur le MÊME test final que le candidat ;
    2. le candidat est enregistré (stade `candidate`) avec sa validation complète ;
    3. PROMOTE → il remplace le champion (l'ancien est archivé dans la même transaction) ;
       sinon      → il est rejeté et le champion en place est conservé (confirmé ou non selon sa propre re-validation) ;
    4. aucun candidat (aucun n'était prometteur en développement) → le test final n'est pas ouvert et le registre n'est pas touché.

Le journal des essais et des consultations du test final est PERSISTANT (`protocol_ledger.sqlite`) : le décompte des essais pour le
Sharpe déflaté et la correction des tests répétés survivent d'un cycle à l'autre. Un modèle n'est jamais promu en dehors du protocole.
"""
from __future__ import annotations

import pathlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .calibration import EPS
from .data import Dataset
from .feature_engineering import model_key
from .labeling import PredictionContract
from .model_registry import ModelRegistry
from .protocol import ProtocolPolicy, ProtocolResult, prepare, run_protocol
from .registry import to_jsonable
from .validation import TrialLedger


def _brier_diff_sample(res: ProtocolResult, dataset: Dataset, contract: PredictionContract) -> dict:
    """Écart de Brier (modèle − fréquence connue) sur le test final : référence de la CUSUM du suivi (`monitor.cusum_check`)."""
    prep = prepare(dataset, contract)
    t_lock = len(dataset.bars) - res.report["policy"]["final_test_bars"]
    rows = np.flatnonzero((np.arange(prep.n) >= t_lock) & prep.usable)
    p = np.clip(res.frame["p_up_calibrated"].to_numpy(float)[rows], EPS, 1 - EPS)
    y, b = prep.y[rows], np.clip(prep.bench[rows], EPS, 1 - EPS)
    d = (p - y) ** 2 - (b - y) ** 2
    return {"n": int(len(d)), "mean": float(d.mean()), "std": float(d.std(ddof=1)), "sample": [round(float(v), 8) for v in d]}


def run_cycle_v3(registry: ModelRegistry, dataset: Dataset, contract: PredictionContract, policy: ProtocolPolicy | None = None,
                 protocol_ledger: TrialLedger | None = None, family_size: int = 1, now: str | None = None) -> dict:
    """Un cycle complet. Retourne le bilan ; le rapport détaillé du protocole est sous `["protocol"]`."""
    policy = policy or ProtocolPolicy()
    ledger = protocol_ledger or TrialLedger()
    label = contract.label_spec()
    key = model_key(dataset.market.name, dataset.symbol, label)
    now = now or datetime.now(timezone.utc).isoformat(timespec="seconds")
    champion = registry.champion(key)
    champ_bundle, note = None, None
    if champion is not None:
        art = registry.load(champion["version_id"])
        if art.get("schema_version") == 2:
            champ_bundle = art
        else:
            note = "champion de schéma 1 : non comparable au protocole 0.3.0 ; il est conservé tel quel (migration explicite requise)"
    res = run_protocol(dataset, contract, policy, ledger, champion=champ_bundle, family_size=family_size, study=key)
    out = {"key": key, "status": res.status, "reasons": res.report.get("reasons", []), "explanation": res.report.get("explanation", ""),
           "protocol_hash": res.report["protocol_hash"], "champion_before": champion["version_id"] if champion else None, "version_id": None,
           "decision": "no_candidate", "champion_after": champion["version_id"] if champion else None, "note": note, "protocol": res.report, "result": res}
    if note is not None:
        registry.log_event(key, "cycle_skipped", {"reason": note, "status": res.status})
        out["decision"] = "skipped"
        return out
    if res.bundle is None:
        registry.log_event(key, "cycle_no_candidate", {"status": res.status, "reasons": res.report.get("reasons"), "protocol_hash": res.report["protocol_hash"]})
        return out
    b = res.bundle
    meta = {"key": key, "kind": "bundle", "trained_at": now, "cutoff": b["train"]["cutoff"], "data_hash": b["train"]["data_hash"], "code_version": b["train"]["code_version"],
            "protocol_hash": res.report["protocol_hash"], "contract_hash": b["contract_hash"], "method": b["method"], "members": b["ensemble"]["members"],
            "weights": b["ensemble"]["weights"], "params": {k: v["params"] for k, v in b["classifiers"].items()}}
    vid = registry.register(b, to_jsonable(meta))
    fin = res.report["final"]
    validation = {"window": {"start": fin["window"][0], "end": fin["window"][1]}, "status": res.status, "protocol_hash": res.report["protocol_hash"],
                  "reasons": res.report["reasons"], "explanation": res.report["explanation"], "failed": fin["failed"],
                  "criteria": [{k: c[k] for k in ("id", "passed")} for c in fin["criteria"]], "power": fin["power"], "dsr": {k: fin["dsr"][k] for k in ("dsr", "retenu", "n_trials")},
                  "alpha_effective": fin["alpha_effective"], "loss_diff": _brier_diff_sample(res, dataset, contract)}
    registry.set_validation(vid, to_jsonable(validation), parent=champion["version_id"] if champion else None)
    out["version_id"] = vid
    if res.status == "PROMOTE":
        registry.promote(vid, "protocole 0.3.0 : tous les critères préétablis satisfaits sur un test final jamais consulté")
        out.update(decision="promoted", champion_after=vid)
    else:
        registry.reject(vid, f"{res.status} : " + "; ".join(res.report["reasons"]))
        out["decision"] = "rejected"
        if champion is not None and res.champion_confirmed is not None:
            registry.set_confirmation(champion["version_id"], bool(res.champion_confirmed), {"protocol_hash": res.report["protocol_hash"], "failed": fin["champion"]["failed"] if fin.get("champion") else []})
            out["champion_confirmed"] = bool(res.champion_confirmed)
    return out


def open_workspace(root) -> tuple[ModelRegistry, TrialLedger]:
    """Registre de modèles et journal des essais PERSISTANTS dans un même espace de travail."""
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    return ModelRegistry(root / "registry"), TrialLedger(root / "protocol_ledger.sqlite")
