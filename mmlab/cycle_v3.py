"""Une SÉANCE d'entraînement du modèle commun : du panel de marchés au registre.

Ordre des opérations (chaque étape écrit dans le journal des essais, que l'interface lit en direct) :

  1. panel      — tous les marchés de la classe d'actifs présents dans le dépôt, variables normalisées, cibles, coûts ;
  2. apprentissage (`inner_cv`) — le modèle commun est ajusté ; chaque palier de rounds est journalisé : c'est la COURBE D'APPRENTISSAGE ;
  3. validation glissante (`outer_wf`) — le même procédé, refait sur des plis successifs : mesure honnête hors échantillon ;
  4. candidats (`candidate`) — logit, arbres, moyenne : un essai compté par candidat (Sharpe déflaté) ; règle de l'écart-type ;
  5. criblage — la direction est-elle au-dessus du hasard hors pli ? Sinon la fenêtre finale n'est PAS ouverte (elle reste intacte) ;
  6. test final verrouillé (`final_test`) — une consultation journalisée, douze critères ;
  7. registre — le modèle est TOUJOURS conservé. Le protocole décide seulement s'il est CONFIRMÉ.

La différence essentielle avec la 0.3.0 : « pas d'avantage démontré » ne signifie plus « rien n'est conservé ». Le modèle appris reste le modèle
courant (non confirmé : probabilités calibrées pour information, position simulée à plat). Il n'est remplacé que par un modèle au moins aussi bon.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import __version__
from .calibration import log_loss_vec, roc_auc
from .evidence import DecisionParams, cluster_auc, criteria, evaluate_window, per_date_mean, sharpe_bar, simulate
from .feature_engineering import model_key, schema_hash
from .importance import permutation_importance
from .labeling import PredictionContract
from .learner import CANDIDATES, fit_pooled
from .model_registry import ModelRegistry
from .panel import Splits, load_panel, make_splits, panel_from_datasets
from .protocol import CODE_PROTOCOL_VERSION, CRITERIA_LABELS, ProtocolPolicy, min_bars_for
from .registry import to_jsonable
from .stats import bootstrap_mean_pvalue, effective_sample_size
from .validation import POOL_INSTRUMENT, TrialLedger, protocol_hash


def open_workspace(root, pace: float | None = None) -> tuple[ModelRegistry, TrialLedger]:
    """Registre de modèles et journal des essais PERSISTANTS dans un même espace de travail."""
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if pace is None:
        pace = float(os.environ.get("MMLAB_LEDGER_PACE", "0.15"))  # l'interface lit les 8 dernières lignes chaque seconde : on ne les écrit pas en rafale
    return ModelRegistry(root / "registry"), TrialLedger(root / "protocol_ledger.sqlite", pace=pace)


# ---------------------------------------------------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------------------------------------------------
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _finite(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _clean(d: dict) -> dict:
    return {k: (_finite(v) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}


class _Trace:
    """Écrit dans le journal des essais au nom de la séance."""

    def __init__(self, ledger: TrialLedger, study: str, instrument: str, phash: str, seed: int):
        self.ledger, self.study, self.instrument, self.phash, self.seed = ledger, study, instrument, phash, seed
        self.n = 0

    def trial(self, stage: str, name: str, metrics: dict, status: str = "kept", reason: str = "", config: dict | None = None) -> int:
        self.n += 1
        return self.ledger.record_trial(self.study, self.instrument, self.phash, stage, name, config=config, metrics=_clean(metrics), seed=self.seed, status=status, reason=reason)


def _session_dir(ws: pathlib.Path) -> pathlib.Path:
    d = ws / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_json(p: pathlib.Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _fallback_splits(panel, policy: ProtocolPolicy) -> Splits | None:
    """Histoire commune trop courte pour un test final : le modèle apprend quand même (calibration en fin de période), mais rien n'est validé."""
    a = panel.arrays()
    did = a["date_id"]
    ids = np.unique(did)
    purge = panel.label.purge + policy.embargo
    if len(ids) < int(250 * max(1.0, panel.bars_per_day)):
        return None
    cal_start = ids[int(len(ids) * 0.8)]
    rows = np.arange(len(did))
    idx_cal, idx_fit = rows[did >= cal_start], rows[did + purge < cal_start]
    if len(idx_fit) < 1500:
        return None
    from .panel import _span

    return Splits(0, int(len(ids)), purge, idx_fit, idx_cal, np.array([], dtype=int), [], {"fit": _span(panel.frame, idx_fit), "cal": _span(panel.frame, idx_cal), "final": ("", "")},
                  ["histoire commune trop courte pour un test final : le modèle apprend, mais rien ne peut être validé"])


def _one_se_choice(gains: dict, ses: dict) -> str:
    """Règle de l'écart-type : le candidat le plus SIMPLE parmi ceux qui ne sont pas moins bons que le meilleur d'un écart-type."""
    best = max(gains, key=lambda c: gains[c])
    ok = [c for c in CANDIDATES if c in gains and gains[c] >= gains[best] - ses[best]]
    return ok[0] if ok else best


def _fmt_pct(x, d=1) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f} %".replace(".", ",")


def _fmt(x, d=3) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.{d}f}".replace(".", ",")


def _out(status: str, decision: str, explanation: str, reasons: list, version_id, before, after, result: dict) -> dict:
    return {"status": status, "decision": decision, "explanation": explanation, "reasons": reasons, "version_id": version_id,
            "champion_before": before, "champion_after": after, "result": result}


# ---------------------------------------------------------------------------------------------------------------------
# La séance
# ---------------------------------------------------------------------------------------------------------------------
def run_cycle_v3(reg: ModelRegistry, ds, contract: PredictionContract, policy: ProtocolPolicy, ledger: TrialLedger, family_size: int = 1, progress=None) -> dict:  # noqa: C901
    t0 = time.time()
    prog = progress or (lambda msg: None)
    label, market, focus = contract.label_spec(), ds.market, ds.symbol
    bpd = max(1.0, 24.0 / float(getattr(market, "bar_hours", 24.0)))  # barres par jour : 1 en quotidien, 6 en bougies de 4 h
    intermediate = not getattr(policy, "allow_final", True)
    pe = policy.with_(mean_block=int(round(policy.mean_block * bpd)))  # blocs de rééchantillonnage en BARRES : 10 jours = 60 barres de 4 h
    key = model_key(market.name, focus, label)
    ws = pathlib.Path(reg.root).parent
    store = getattr(ds, "store_dir", None)
    champion_before = reg.champion(key)

    # -- 1. panel -------------------------------------------------------------------------------------------------------
    prog("Assemblage du panel de marchés")
    if store is not None:
        panel = load_panel(store, market.name, label, min_bars=min_bars_for(market, policy), cache_dir=ws / "cache" / "features", progress=prog)
    else:
        panel = panel_from_datasets([ds], label, min_bars=min_bars_for(market, policy))
    if focus not in panel.symbols:
        why = next((s["reason"] for s in panel.skipped if s["symbol"] == focus), "raison inconnue")
        raise ValueError(f"{focus} ne peut pas participer au modèle commun : {why}")
    a = panel.arrays()
    cfg = policy.learner_config()
    contract_h = contract.contract_hash()
    phash = protocol_hash(contract, policy.as_dict())
    ledger.register_protocol(phash, contract_h, {"policy": policy.as_dict(), "contract": contract.as_dict(), "code": CODE_PROTOCOL_VERSION})
    panel_hash = hashlib.sha256(json.dumps({"hashes": sorted(panel.data_hashes.items()), "label": label.as_dict(), "policy": policy.policy_hash(),
                                            "schema": schema_hash(panel.feature_names, label), "code": __version__}, sort_keys=True).encode()).hexdigest()[:16]
    sess_file = _session_dir(ws) / f"{key}__{panel_hash}.json"
    hist_file = _session_dir(ws) / f"{key}__history.json"

    # -- séance déjà réalisée à l'identique : rien de nouveau à apprendre, aucune nouvelle consultation du test final ---------------------
    prev = _load_json(sess_file)
    if prev and champion_before is not None and prev.get("out", {}).get("version_id") in {v["version_id"] for v in reg.versions(key)}:
        res = prev["result"]
        res.update(focus=focus, reused=True)
        o = prev["out"]
        note = "Séance déjà réalisée à l'identique (mêmes données, même protocole) : résultats repris, aucun nouvel apprentissage et aucune nouvelle consultation du test final. "
        return _out(o["status"], o["decision"], note + o.get("explanation", ""), o.get("reasons", []), o.get("version_id"), champion_before, reg.champion(key), res)

    base_res: dict = {"key": key, "focus": focus, "market": market.name, "label": label.as_dict(), "policy": policy.as_dict(), "protocol_hash": phash, "contract_hash": contract_h,
                      "panel_hash": panel_hash, "panel": {**panel.summary(), "assets": panel.asset_info, "causality": panel.causality}, "code_version": __version__,
                      "reused": False, "started_at": _now()}

    # -- 2. découpage ---------------------------------------------------------------------------------------------------------
    splits = make_splits(panel, int(policy.final_test_bars * bpd), policy.n_folds, policy.cal_frac, policy.wf_frac, policy.embargo, policy.max_final_share, policy.min_dates)
    if splits is None:
        splits = _fallback_splits(panel, policy)
    if splits is None:
        n_dates = int(len(np.unique(a["date_id"])))
        expl = (f"Pas assez de données communes pour entraîner : {panel.n_rows} observations sur {n_dates} dates ({len(panel.symbols)} marché(s)). "
                f"Il faut au moins environ {max(policy.min_dates, 250)} dates de bougies exploitables après le calcul des variables (une centaine de barres d'échauffement sont perdues par actif).")
        base_res.update(status="NO_CHAMPION", explanation=expl, final_test_opened=False, seconds=round(time.time() - t0, 1))
        return _out("NO_CHAMPION", "no_model", expl, ["histoire commune trop courte"], None, champion_before, champion_before, base_res)
    sealed_note = splits.notes[:]
    trace = _Trace(ledger, key, focus, phash, policy.seed)
    horizon = label.horizon

    # -- 3. APPRENTISSAGE : le modèle commun est ajusté, chaque palier est journalisé ------------------------------------------------------
    prog("Apprentissage du modèle commun")
    every = max(cfg.checkpoint_every, 20)

    def on_curve(kind: str, info: dict) -> None:
        if kind == "lin":
            trace.trial("inner_cv", "logit", {"val_loss": info["val_loss"], "base_loss": info["base_loss"]}, config={"C": info["best_C"]})
        elif kind == "dir" and info["round"] % every == 0:
            trace.trial("inner_cv", f"dir {info['round']:03d}", {"auc": info["val_auc"], "val_loss": info["val_loss"], "train_loss": info["train_loss"], "base_loss": info["base_loss"]})
        elif kind == "vol" and info["round"] % every == 0:
            trace.trial("inner_cv", f"vol {info['round']:03d}", {"r2": info["val_r2"], "train_r2": info["train_r2"]})

    try:
        model = fit_pooled(a, splits.idx_fit, splits.idx_cal, splits.purge, cfg, on_curve)
    except ValueError as exc:
        expl = f"Entraînement impossible : {exc}."
        base_res.update(status="NO_CHAMPION", explanation=expl, final_test_opened=False, seconds=round(time.time() - t0, 1))
        return _out("NO_CHAMPION", "no_model", expl, [str(exc)], None, champion_before, champion_before, base_res)
    ppy = market.periods_per_year

    # -- 4. VALIDATION GLISSANTE : mesure honnête de ce que le procédé apprend hors échantillon ---------------------------------------------------
    prog("Validation glissante")
    fold_rows, oos = [], {"rows": [], "s_hat": [], "bench": [], "p": {c: [] for c in CANDIDATES}, "daily": {c: ([], []) for c in CANDIDATES}}
    for f in splits.folds:
        try:
            m = fit_pooled(a, f["fit"], f["cal"], splits.purge, cfg)
        except ValueError:
            continue
        te = f["test"]
        pr = m.predict(a["X"][te])
        prm_f = DecisionParams.build(policy, market, m.dist)
        aucs = {}
        for c in CANDIDATES:
            p = pr["cal"][c]
            aucs[c] = float(roc_auc(p, a["up"][te]))
            sim = simulate(a, te, p, pr["s_hat"], prm_f, horizon)
            oos["p"][c].append(p)
            oos["daily"][c][0].append(sim["date_ids"])
            oos["daily"][c][1].append(sim["daily"])
            gain = float(np.mean(log_loss_vec(np.full(len(te), m.base_rate), a["up"][te]) - log_loss_vec(p, a["up"][te])))
            trace.trial("outer_wf", f"f{f['fold']} {c}", {"auc": aucs[c], "log_loss_gain": gain, "n": int(len(te))})
        yv = a["y_vol"][te]
        okv = np.isfinite(yv)
        den = float(np.sum((yv[okv] - m.vol_mean) ** 2))
        vol_r2 = float(1.0 - np.sum((yv[okv] - pr["y_vol"][okv]) ** 2) / den) if den > 1e-12 and okv.any() else None
        oos["rows"].append(te)
        oos["s_hat"].append(pr["s_hat"])
        oos["bench"].append(np.full(len(te), m.base_rate))
        fold_rows.append({"fold": f["fold"], "start": f["start"], "end": f["end"], "n_fit": int(len(f["fit"])), "n_test": int(len(te)), "auc": aucs, "vol_r2": vol_r2,
                          "dir_learned": bool(m.curves["dir"]["learned"]), "vol_learned": bool(m.curves["vol"]["learned"])})

    # -- 5. CANDIDATS (essais comptés), sélection, criblage ---------------------------------------------------------------------------------------
    prog("Comparaison des candidats")
    candidates: dict = {}
    selection = {"rule": "règle de l'écart-type : le plus simple parmi les candidats non moins bons que le meilleur d'un écart-type", "chosen": "logit", "gains": {}, "ses": {}}
    n_oos = 0
    if fold_rows:
        rows_oos = np.concatenate(oos["rows"])
        n_oos = int(len(rows_oos))
        did, y = a["date_id"][rows_oos], a["up"][rows_oos]
        bench = np.concatenate(oos["bench"])
        for c in CANDIDATES:
            p = np.concatenate(oos["p"][c])
            disc = cluster_auc(p, y, did, pe.dev_boot, pe.mean_block, pe.seed)
            d_ll = per_date_mean(did, log_loss_vec(bench, y) - log_loss_vec(p, y))  # > 0 : le candidat fait mieux que la fréquence de hausse connue
            gain, se = float(d_ll.mean()), float(d_ll.std(ddof=1) / np.sqrt(max(effective_sample_size(d_ll), 2.0))) if len(d_ll) > 2 else 0.0
            ids = np.concatenate(oos["daily"][c][0])
            daily = np.concatenate(oos["daily"][c][1])
            order = np.argsort(ids, kind="stable")
            sr = sharpe_bar(daily[order])
            candidates[c] = {"auc": disc["auc"], "auc_ci": [disc["ci_low"], disc["ci_high"]], "p_value": disc["p_value"], "log_loss_gain": gain, "se": se,
                             "sr_bar": sr, "sharpe": sr * float(np.sqrt(ppy)), "n_obs": n_oos, "n_dates": disc["n_dates"]}
            selection["gains"][c], selection["ses"][c] = gain, se
            if intermediate:  # séance intermédiaire : mesure de développement, mais PAS un essai compté pour le Sharpe déflaté
                trace.trial("outer_wf", f"dev {c}", {"auc": disc["auc"], "log_loss_gain": gain}, status="kept")
            else:
                trace.trial("candidate", c, {"auc": disc["auc"], "sr_bar": sr, "net_sharpe": sr * float(np.sqrt(ppy)), "log_loss_gain": gain}, status="kept")
        selection["chosen"] = _one_se_choice(selection["gains"], selection["ses"])
    else:
        sealed_note.append("aucun pli de validation glissante possible : candidat le plus simple retenu, aucune preuve hors pli")
    chosen = selection["chosen"]
    dev = candidates.get(chosen, {})
    screen = {"auc": dev.get("auc"), "p_value": dev.get("p_value"), "alpha": policy.screen_alpha,
              "passed": bool(dev and dev["auc"] is not None and np.isfinite(dev["auc"]) and dev["auc"] > 0.5 and dev["p_value"] <= policy.screen_alpha)}

    # -- 6. artefact et enregistrement du candidat ----------------------------------------------------------------------------------------------
    prm = DecisionParams.build(policy, market, model.dist)
    panel_end = str(panel.frame["date"].max())[:10]
    artifact = {"schema_version": 3, "kind": "pooled_v4", "market": market.name, "label": label.as_dict(), "feature_columns": list(panel.feature_names), "schema_hash": schema_hash(panel.feature_names, label),
                "model": model, "selected": chosen, "decision_params": prm.as_dict(), "base_rate": model.base_rate, "universe": list(panel.symbols), "universe_size": len(panel.symbols),
                "trained_through": panel_end, "protocol_hash": phash, "contract_hash": contract_h, "code_version": __version__, "policy": policy.as_dict()}
    report = {"key": key, "kind": "pooled_v4", "trained_at": _now(), "cutoff": splits.dates["cal"][1], "data_hash": panel_hash, "code_version": __version__, "universe_size": len(panel.symbols),
              "n_rows": panel.n_rows, "selected": chosen, "protocol_hash": phash, "final_window": splits.dates["final"]}
    version_id = reg.register(artifact, report)

    # -- 7. TEST FINAL VERROUILLÉ ----------------------------------------------------------------------------------------------------------------------
    final = None
    final_opened = False
    crit: list = []
    n_looks = 0
    open_info = None
    n_final = int(len(splits.idx_final))
    if n_final == 0:
        trace.trial("final_test", "scellé", {}, status="abandoned", reason="histoire trop courte : aucun test final possible")
    elif intermediate:
        trace.trial("final_test", "scellé", {"auc": dev.get("auc")}, status="abandoned", reason="séance intermédiaire de campagne : la fenêtre finale est réservée à la séance finale et reste intacte")
    elif not screen["passed"]:
        trace.trial("final_test", "scellé", {"auc": dev.get("auc")}, status="abandoned", reason="criblage : aucune direction au-dessus du hasard hors pli ; la fenêtre finale reste intacte")
    else:
        prog("Test final verrouillé")
        fs, fe = splits.dates["final"]
        open_info = ledger.record_opening(f"{POOL_INSTRUMENT}:{market.name}", contract_h, phash, fs, fe, "décision")
        ledger.record_opening(focus, contract_h, phash, fs, fe, "décision")
        n_looks = int(open_info["n_overlap"])
        final_opened = True
        pr_f = model.predict(a["X"][splits.idx_final])
        final = evaluate_window(a, splits.idx_final, pr_f["cal"][chosen], pr_f["s_hat"], prm, horizon, model.base_rate, pe, pe.n_boot, pe.seed, symbols=panel.symbols)
        crit = criteria(final, pe, len(panel.symbols), n_oos, n_looks, ledger.sharpe_trials(key), ledger.count(key, "candidate"))
        crit[0]["value"]["n_test"] = final["n_dates"]
        for cr in crit:
            cr["label"] = CRITERIA_LABELS[cr["id"]]
        final["window"] = [fs, fe]
        final["alpha_effective"] = policy.alpha / (1.0 + n_looks) / max(1, family_size)
        trace.trial("final_test", "final", {"auc": final["discrimination"]["auc"], "net_sharpe": final["sharpe"]["sharpe"], "brier_skill": final["calibration"]["brier_skill"]},
                    status="kept" if all(c["passed"] for c in crit) else "rejected", reason="; ".join(c["label"] for c in crit if not c["passed"]))
    evidence_ok = bool(final_opened and crit and all(c["passed"] for c in crit))

    # -- 8. DÉCISION et registre ------------------------------------------------------------------------------------------------------------------------
    failed = [c for c in crit if not c["passed"]]
    old_art, old_ok, old_check, regress = None, False, None, False
    if champion_before is not None:
        try:
            old_art = reg.load(champion_before["version_id"])
            if old_art.get("schema_hash") != artifact["schema_hash"]:
                old_art = None
        except Exception:  # noqa: BLE001  (artefact illisible : le champion n'est plus utilisable comme référence)
            old_art = None
    if champion_before is not None and final_opened and old_art is not None:
        pr_o = old_art["model"].predict(a["X"][splits.idx_final])
        prm_o = DecisionParams(**old_art["decision_params"])
        ev_o = evaluate_window(a, splits.idx_final, pr_o["cal"][old_art["selected"]], pr_o["s_hat"], prm_o, horizon, old_art["base_rate"], pe, pe.dev_boot, pe.seed, full=True)
        crit_o = criteria(ev_o, pe, len(panel.symbols), n_oos, n_looks, ledger.sharpe_trials(key), ledger.count(key, "candidate"))
        yf, didf = a["up"][splits.idx_final], a["date_id"][splits.idx_final]
        d = per_date_mean(didf, log_loss_vec(pr_f["cal"][chosen], yf) - log_loss_vec(pr_o["cal"][old_art["selected"]], yf))
        p_better = bootstrap_mean_pvalue(d, "less", pe.dev_boot, pe.mean_block, pe.seed)["p_value"]
        p_worse = bootstrap_mean_pvalue(d, "greater", pe.dev_boot, pe.mean_block, pe.seed)["p_value"]
        old_ok = bool(champion_before["confirmed"] and all(c["passed"] for c in crit_o))
        regress = bool(float(d.mean()) > policy.nonregression_tol and p_worse <= 0.2)
        old_check = {"revalidated": True, "confirmed": old_ok, "failed": [CRITERIA_LABELS[c["id"]] for c in crit_o if not c["passed"]], "mean_log_loss_diff_new_minus_old": float(d.mean()),
                     "p_candidate_better": p_better, "p_candidate_worse": p_worse}
    elif champion_before is not None:
        old_ok = bool(champion_before["confirmed"])  # fenêtre finale non ouverte : la confirmation en place ne peut être ni renouvelée ni retirée
        old_check = {"revalidated": False, "confirmed": old_ok}

    status, decision, reasons = "INSUFFICIENT_EVIDENCE", "working_model", []
    if evidence_ok and champion_before is not None and old_ok and old_check.get("p_candidate_better", 1.0) > policy.alpha:
        status, decision = "KEEP_CHAMPION", "champion_kept"
        reasons.append("le champion confirmé reste en place : le nouveau modèle ne l'a pas démontré meilleur (test apparié)")
    elif evidence_ok:
        status, decision = "PROMOTE", "promoted"
    elif champion_before is not None and old_ok:
        status, decision = "KEEP_CHAMPION", "champion_kept"
        reasons.append("le champion confirmé reste en place : le nouveau modèle n'a pas démontré d'avantage")
    elif champion_before is not None and regress:
        status, decision = "KEEP_CHAMPION", "champion_kept"
        reasons.append("le nouveau modèle est moins bon que le modèle en place sur la fenêtre finale : le modèle en place est conservé")
    if status == "INSUFFICIENT_EVIDENCE":
        if not final_opened:
            reasons.append("séance intermédiaire : la fenêtre finale est réservée à la séance finale" if intermediate else f"criblage : AUC hors pli {_fmt(screen['auc'])} (p = {_fmt(screen['p_value'], 2)}) : pas au-dessus du hasard ; le test final n'est pas ouvert" if fold_rows and screen["auc"] is not None
                           else "histoire trop courte pour valider quoi que ce soit")
        reasons += [c["label"] for c in failed]

    if status == "PROMOTE":
        reg.promote(version_id, "douze critères du test final satisfaits")
    elif status == "KEEP_CHAMPION":
        reg.archive(version_id, "nouveau modèle non retenu : " + reasons[0])
        if champion_before is not None and final_opened and not old_ok and champion_before["confirmed"]:
            reg.set_confirmation(champion_before["version_id"], False, {"reason": "re-validation échouée sur la fenêtre finale", **(old_check or {})})
        elif champion_before is not None and old_check and old_check.get("revalidated") and old_ok and not champion_before["confirmed"]:
            reg.set_confirmation(champion_before["version_id"], True, old_check)
    else:  # modèle de travail : conservé, non confirmé
        reg.promote(version_id, "modèle appris conservé : aucun avantage démontré")
        reg.set_confirmation(version_id, False, {"reason": "; ".join(reasons) or "aucun avantage démontré"})
    if final_opened or crit:
        reg.set_validation(version_id, to_jsonable({"status": status, "criteria": crit, "window": splits.dates["final"], "screen": screen}), champion_before["version_id"] if champion_before else None)
    champion_after = reg.champion(key)

    # -- 9. synthèse -----------------------------------------------------------------------------------------------------------------------------------------------
    curves = model.curves
    dir_curve, vol_curve = curves["dir"], curves["vol"]
    imp_rows = splits.idx_cal if len(splits.idx_cal) else splits.idx_fit
    importance = permutation_importance(model, chosen, a, imp_rows, seed=policy.seed)
    learned = {"direction_val_auc_best": _finite(max(dir_curve["val_auc"])) if dir_curve["val_auc"] else None, "direction_oos_auc": _finite(dev.get("auc")),
               "direction_learned": bool(dir_curve["learned"]), "vol_r2_best": _finite(max(vol_curve["val_r2"])) if vol_curve["val_r2"] else None,
               "vol_persistence_r2": _finite(vol_curve["persistence_r2"]), "vol_learned": bool(vol_curve["learned"])}
    history = _load_json(hist_file) or []
    entry = {"ts": _now(), "n_assets": len(panel.symbols), "n_rows": panel.n_rows, "end": panel_end, "dir_oos_auc": learned["direction_oos_auc"], "vol_r2": learned["vol_r2_best"],
             "final_auc": _finite(final["discrimination"]["auc"]) if final else None, "status": status, "version_id": version_id}
    history.append(entry)
    hist_file.write_text(json.dumps(to_jsonable(history), ensure_ascii=False, indent=1), encoding="utf-8")

    n_assets, n_rows = len(panel.symbols), panel.n_rows
    bar_txt = f" (bougies de {float(market.bar_hours):g} h)" if bpd > 1 else ""
    head = f"Modèle commun « {market.name} »{bar_txt} : {n_assets} marché(s), {f'{n_rows:,}'.replace(',', ' ')} observations jusqu'au {panel_end}. "
    learn_txt = (f"Ce qu'il a appris : la volatilité (R² hors échantillon {_fmt(learned['vol_r2_best'], 2)} contre {_fmt(learned['vol_persistence_r2'], 2)} pour la simple persistance)"
                 f" ; la direction (AUC hors pli {_fmt(learned['direction_oos_auc'])}, 0,5 = hasard). ")
    if status == "PROMOTE":
        explanation = head + learn_txt + "Les douze critères du test final sont satisfaits : le modèle est confirmé, les positions simulées sont autorisées (aucun ordre réel)."
    elif status == "KEEP_CHAMPION":
        explanation = head + learn_txt + (reasons[0] if reasons else "le modèle en place est conservé") + "."
    else:
        failed_ids = [c["id"] for c in failed]
        detected = bool(final_opened and final and "discrimination" not in failed_ids)
        if not final_opened and intermediate:
            why = "séance intermédiaire de campagne : la fenêtre finale est réservée à la séance finale et reste intacte"
        elif not final_opened:
            why = ("aucune direction au-dessus du hasard hors pli : le test final reste fermé et intact" if (n_final and fold_rows) else "l'histoire commune est trop courte pour valider")
        elif detected:
            why = (f"un avantage de direction est détecté au test final (AUC {_fmt(final['discrimination']['auc'])}) mais {len(failed)} critère(s) sur {len(crit)} ne sont pas satisfaits : "
                   + " ; ".join(c["label"] for c in failed))
        else:
            why = f"{len(failed)} critère(s) sur {len(crit)} non satisfait(s) au test final, dont la discrimination (AUC {_fmt(final['discrimination']['auc'])})"
        power = ""
        if final and final.get("power") and not detected:
            power = (" Le test avait la puissance de détecter un avantage plausible : l'absence de preuve est une information."
                     if final["power"]["adequate"] else " Le test était trop court pour détecter un avantage plausible : cela ne prouve pas qu'il n'y en a pas.")
        explanation = (head + learn_txt + f"Le modèle est conservé et utilisable, mais non confirmé : {why}.{power} "
                       "Ses probabilités sont calibrées et données pour information ; la position simulée reste à plat.")
    res = {**base_res, "status": status, "decision": decision, "explanation": explanation, "reasons": reasons, "final_test_opened": final_opened, "version_id": version_id,
           "model": {"selected": chosen, "universe": list(panel.symbols), "n_fit": model.n_fit, "n_cal": model.n_cal, "base_rate": model.base_rate, "dist": model.dist, "trained_through": panel_end,
                     "warnings": model.warnings, "decision_params": prm.as_dict()},
           "splits": {"final_bars_effective": splits.final_bars, "purge": splits.purge, "dates": splits.dates, "n_dates": splits.n_dates, "n_fit_rows": int(len(splits.idx_fit)),
                      "n_cal_rows": int(len(splits.idx_cal)), "n_final_rows": n_final, "notes": sealed_note},
           "learning": {"curves": curves, "learned": learned, "folds": fold_rows, "history": history, "importance": importance, "config": cfg.as_dict()},
           "development": {"candidates": candidates, "selection": selection, "screening": screen, "n_oos_rows": n_oos, "seconds": round(time.time() - t0, 1), "trials_logged": trace.n},
           "final": final, "criteria": crit, "n_looks": n_looks, "champion": old_check, "per_asset": (final or {}).get("per_asset", []),
           "champion_before": champion_before["version_id"] if champion_before else None, "champion_after": champion_after["version_id"] if champion_after else None,
           "seconds": round(time.time() - t0, 1)}
    sess_file.write_text(json.dumps({"result": to_jsonable(res), "out": to_jsonable({"status": status, "decision": decision, "explanation": explanation, "reasons": reasons, "version_id": version_id})},
                                    ensure_ascii=False), encoding="utf-8")
    return _out(status, decision, explanation, reasons, version_id, champion_before, champion_after, res)
