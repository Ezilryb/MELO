"""Rapports 0.3.0 — des livrables DISTINCTS, chacun répondant à une question différente.

    data_audit.html        D'où viennent les données, que valent-elles, suffisent-elles ?            (`real_data.audit`)
    training_report.html   Qu'a appris le système, avec quels paramètres, et comment a-t-il choisi ?
    validation_report.html Le modèle choisi a-t-il un avantage DÉMONTRÉ, net de coûts, sur un test jamais consulté ?
    predictions.csv        Chaque prédiction, avec tout ce qu'il faut pour la juger a posteriori.
    monitoring_report.html Que s'est-il passé depuis ? (prédictions contre issues, dérives, état du champion)

Aucun rapport ne se contente d'un verdict vert/rouge : chacun montre l'incertitude, les coûts, les références et les limites.
"""
from __future__ import annotations

import json
import pathlib
import platform
import sys

import numpy as np
import pandas as pd

from . import __version__
from .protocol import PROTOCOL_CODE_VERSION, ProtocolResult
from .registry import code_fingerprint, to_jsonable
from .report_html import (STATUS_TEXT, badge, banner, criterion, esc, fmt, kpis, kv, page, pct, raw, svg_bars, svg_lines, svg_reliability, table)


def _env() -> dict:
    import scipy
    import sklearn

    return {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__, "mmlab": __version__, "protocol_code": PROTOCOL_CODE_VERSION, "code_fingerprint": code_fingerprint()}


def _write(out_dir, name: str, html_: str, data: dict | None = None):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hp = out / f"{name}.html"
    hp.write_text(html_, encoding="utf-8")
    jp = None
    if data is not None:
        jp = out / f"{name}.json"
        jp.write_text(json.dumps(to_jsonable(data), ensure_ascii=False, indent=1), encoding="utf-8")
    return hp, jp


# ---------------------------------------------------------------------------
# B. Rapport d'apprentissage
# ---------------------------------------------------------------------------
def training_report(res: ProtocolResult, out_dir) -> tuple[pathlib.Path, pathlib.Path]:
    """Modèles entraînés, paramètres appris, poids des variables / modèles / actifs, calibration, comparaison des algorithmes."""
    rep = res.report
    dev = rep.get("development")
    h = []
    if dev is None:
        h.append(banner(esc(rep.get("explanation", "aucun entraînement n'a eu lieu")), "warn"))
        return _write(out_dir, "training_report", page("Rapport d'apprentissage", "".join(h), "", __version__), {"report": rep, "environment": _env()})
    sel, cands, split = dev["selection"], dev["candidates"], rep["split"]
    h.append(kpis([("Candidat retenu", sel["chosen"], "règle de l'écart-type"), ("Observations hors pli", fmt(dev["n_oof_obs"]), f"{len(dev['folds'])} plis"),
                   ("Essais journalisés", fmt(dev["trials_logged"]), "y compris rejetés"), ("PBO", fmt(dev["pbo"].get("pbo"), 2), "≈ 0,5 sur du bruit pur")]))
    h.append(banner("<b>Rien ici n'est une preuve d'avantage</b> : ce rapport décrit l'apprentissage sur le DÉVELOPPEMENT. Seul le test final (rapport de validation) peut démontrer quelque chose.", "info"))
    h.append("<h2>1. Contrat de prédiction</h2>" + kv([(k, v) for k, v in rep["contract_description"]]))
    h.append("<h2>2. Fenêtres chronologiques</h2>")
    h.append(table(["Pli", "Entraînement", "Calibration", "Évaluation", "n entr.", "n cal.", "n éval."],
                   [[f["k"], f"{f['train'][0]} → {f['train'][1]}", f"{f['cal'][0]} → {f['cal'][1]}", f"{f['eval'][0]} → {f['eval'][1]}", f["n_train"], f["n_cal"], f["n_eval"]] for f in split["folds"]]))
    h.append(f"<p>Développement : <b>{esc(split['dev'][0])} → {esc(split['dev'][1])}</b> · Test final verrouillé : <b>{esc(split['final_test'][0])} → {esc(split['final_test'][1])}</b> "
             "(aucun prix de cette période n'entre dans l'apprentissage, la calibration, la sélection ni le réglage ; la purge est déduite du contrat de label).</p>")
    h.append("<h2>3. Comparaison des candidats (hors pli)</h2>")
    rows = []
    for c, m in cands.items():
        cal, dist = m["calibration"], m["distribution"]
        cc = cal.get("calibration", {})
        rows.append([c + (" ✓" if c == sel["chosen"] else ""), f"{fmt(m['gain_logloss'], 5)} ± {fmt(m['gain_se'], 5)}", f"{fmt(m['auc'], 3)} (p = {fmt(m['auc_p'], 2)})",
                     fmt(cc.get("brier_skill"), 4), fmt(cc.get("ece"), 3), fmt(dist.get("pinball_skill_mean"), 4), fmt(dist.get("coverage_90"), 3), fmt(m["net_sharpe"], 2),
                     pct(m["flat_share"], 0)])
    h.append(table(["Candidat", "Gain de log-loss ± ET", "AUC (p)", "Brier skill", "ECE", "Pinball skill", "Couverture 90 %", "Sharpe net hors pli", "À plat"], rows))
    h.append(f"<p>{esc(sel['rationale'])}. Le gain de log-loss est mesuré contre la fréquence de hausse connue à la date de décision ; <b>un gain négatif signifie que le modèle fait moins bien que la référence naïve</b>. "
             f"Le Sharpe net hors pli est une mesure de DÉVELOPPEMENT, sur peu d'observations et après sélection : il ne prouve rien.</p>")
    cal_c = cands[sel["chosen"]]["calibration"].get("calibration", {})
    if cal_c.get("reliability"):
        h.append("<h3>Calibration du candidat retenu (hors pli)</h3>" + svg_reliability(cal_c["reliability"]) +
                 f"<p class='mute'>Pente de calibration : {fmt(cal_c['slope']['slope'], 2)} (1 = parfaite ; &lt; 1 = probabilités trop extrêmes). Tranches creuses (peu d'observations) : cercles vides.</p>")
    h.append("<h2>4. Paramètres appris et réglage imbriqué</h2>")
    rows = []
    for f in dev["folds"]:
        for kind, m in f["models"].items():
            grid = "; ".join(f"{json.dumps(g['params'])} → {fmt(g['cv_loss'], 5)}" for g in m["tune"] if g["cv_loss"] is not None) or "aucun réglage (point unique ou données insuffisantes)"
            cal = m["calibration"]
            rows.append([f["k"], kind, json.dumps(m["params"]), grid, f"{cal['method']}" + (f" (pente {fmt(cal.get('slope_on_standardized_logit'), 2)}, ord. {fmt(cal.get('intercept'), 3)}, n = {cal.get('n_fit')})" if cal["method"] == "platt" else "")])
    h.append(table(["Pli", "Modèle", "Paramètres retenus", "Grille (perte de validation interne)", "Calibrateur"], rows))
    h.append("<h2>5. Les trois systèmes de poids (à ne pas confondre)</h2>")
    h.append("<h3>5a. Poids des VARIABLES (à l'intérieur d'un modèle)</h3>")
    imp_any = False
    for kind, st in dev["feature_importance"].items():
        if st.get("features"):
            imp_any = True
            h.append(f"<p><b>{esc(kind)}</b> · corrélation de classement entre plis : {fmt(st['rank_correlation_between_folds'], 2)} · variables utiles dans ≥ 80 % des plis : "
                     f"{esc(', '.join(st['consistently_useful']) or 'aucune')}</p>" +
                     table(["Variable", "Importance moyenne (Δ log-loss)", "Écart-type", "Plis positifs"], [[r["feature"], fmt(r["mean"], 5), fmt(r["std"], 5), pct(r["share_positive"], 0)] for r in st["features"][:10]]))
    if not imp_any:
        h.append("<p class='mute'>Importance par permutation non calculée pour cette exécution (diagnostics de développement désactivés).</p>")
    coefs = [f["models"].get("logit", {}).get("standardized_coefficients") for f in dev["folds"]]
    coefs = [c for c in coefs if c]
    if coefs:
        names = list(coefs[0])
        M = np.array([[c[n] for n in names] for c in coefs])
        h.append("<p><b>Coefficients standardisés de la régression logistique</b> (signe et grandeur ; un signe qui change d'un pli à l'autre est un avertissement)</p>" +
                 table(["Variable", "Moyenne", "Min", "Max", "Signe constant"], [[n, fmt(M[:, i].mean(), 4), fmt(M[:, i].min(), 4), fmt(M[:, i].max(), 4), "oui" if (M[:, i] > 0).all() or (M[:, i] < 0).all() else "NON"]
                                                                          for i, n in enumerate(names)]))
    h.append("<h3>5b. Poids des MODÈLES (empilement)</h3>")
    ew = dev.get("ensemble_weights")
    if ew:
        st = ew["stability"]
        h.append(table(["Pli", "n d'apprentissage"] + list(ew["final"]), [[x["fold"], x["n"]] + [fmt(x["w"][k], 3) for k in ew["final"]] for x in ew["history"]]) +
                 f"<p>Poids finaux (tous plis) : {esc(', '.join(f'{k} = {v:.3f}' for k, v in ew['final'].items()))}. Stabilité : "
                 f"{esc('stable' if st.get('stable') else ('INSTABLE' if st.get('stable') is False else st.get('note', 'non mesurable')))}. Les poids du pli k n'utilisent que les plis antérieurs ; "
                 "le pli 1 a des poids égaux imposés. L'ensemble n'est retenu que s'il bat le meilleur modèle seul en log-loss ET en Sharpe net.</p>")
    else:
        h.append("<p class='mute'>Un seul modèle : pas d'empilement.</p>")
    h.append("<h3>5c. Poids des ACTIFS (allocation de portefeuille)</h3><p class='mute'>Non applicable à cette étude (un seul actif). Voir <code>portfolio_simulator</code> pour l'allocation multi-actifs.</p>")
    h.append("<h2>6. Essais, multiplicité et reproductibilité</h2>")
    h.append(kv([("Protocole (empreinte)", raw(f"<code>{esc(rep['protocol_hash'])}</code>")), ("Contrat (empreinte)", raw(f"<code>{esc(rep['contract_hash'])}</code>")),
                 ("Essais journalisés dans l'étude", dev["trials_logged"]), ("Graine", rep["policy"]["seed"]), ("Empreinte des données", rep["data"]["fingerprint"]),
                 ("Code", f"{__version__} · {code_fingerprint()}"), ("Probabilité de surajustement du backtest (PBO)", f"{fmt(dev['pbo'].get('pbo'), 2)} — {dev['pbo'].get('note', '')}")]))
    h.append("<details><summary>Politique complète (tous les seuils, fixés avant les résultats)</summary><pre>" + esc(json.dumps(rep["policy"], indent=1, ensure_ascii=False)) + "</pre></details>")
    return _write(out_dir, "training_report", page("Rapport d'apprentissage", "".join(h), f"{rep['instrument']} · {rep['market']}", __version__),
                  {"contract": rep["contract"], "policy": rep["policy"], "split": split, "development": dev, "protocol_hash": rep["protocol_hash"], "environment": _env(),
                   "assumptions": rep["assumptions"]})


# ---------------------------------------------------------------------------
# C. Rapport de validation
# ---------------------------------------------------------------------------
def validation_report(res: ProtocolResult, out_dir) -> tuple[pathlib.Path, pathlib.Path]:
    """Test indépendant, performances nettes, incertitude, drawdown, coûts, robustesse, références : et la décision."""
    rep, st = res.report, res.status
    h = [f'<p><span class="status s-{st}">{esc(st)}</span> &nbsp; <b>{esc(STATUS_TEXT[st])}</b></p>', f"<p>{esc(rep.get('explanation', ''))}</p>"]
    if rep.get("reproduction"):
        h.append(banner("<b>Rejeu d'audit</b> : ce résultat reproduit une consultation déjà faite ; il ne peut promouvoir aucun modèle.", "warn"))
    summary = {"status": st, "reasons": rep.get("reasons", []), "explanation": rep.get("explanation", ""), "protocol_hash": rep["protocol_hash"], "contract_hash": rep["contract_hash"],
               "final_test_opened": bool(rep.get("final_opened")), "family": rep["study"], "package_version": __version__, "environment": _env(), "not_covered": rep["not_covered"]}
    fin = rep.get("final")
    if not fin:
        h.append(banner("<b>Le test final n'a pas été ouvert</b> : il reste disponible et n'a pas été consulté. Raison : " + esc(", ".join(rep.get("reasons", []))), "info"))
        if rep.get("power_dev"):
            pw = rep["power_dev"]
            h.append(kv([("Sharpe annualisé minimal détectable en développement", fmt(pw["mde_sharpe_annual"], 2)), ("Sharpe « plausible » fixé par le protocole", fmt(pw["max_plausible_sharpe"], 2))]))
        h.append("<h3>Limites</h3><ul>" + "".join(f"<li>{esc(x)}</li>" for x in rep["not_covered"]) + "</ul>")
        return _finish_validation(out_dir, rep, h, summary)
    h.append(kpis([("Fenêtre du test final", fin["window"][0][:10] + " → " + fin["window"][1][:10], f"{fin['metrics']['base']['n_obs']} barres"),
                   ("Sharpe net (coûts de base)", fmt(fin["sharpe"]["sharpe"], 2), f"IC 95 % [{fmt(fin['sharpe']['ci_low'], 2)} ; {fmt(fin['sharpe']['ci_high'], 2)}]"),
                   ("Sharpe déflaté", fmt(fin["dsr"]["dsr"], 3), f"{fin['dsr']['n_trials']} essais journalisés"),
                   ("Niveau corrigé α", fmt(fin["alpha_effective"], 4), f"{fin['n_overlap_prior_looks']} consultation(s) antérieure(s) chevauchante(s)")]))
    h.append("<h2>1. Critères préétablis</h2><p class='mute'>Fixés avant d'observer le résultat ; <b>tous</b> sont nécessaires.</p>" + "".join(criterion(c) for c in fin["criteria"]))
    summary["criteria"] = fin["criteria"]
    h.append("<h2>2. Performance NETTE selon les coûts</h2>")
    rows = []
    for sc, label in (("base", "base"), ("adverse", "défavorable (×2)"), ("stress", "stress (×3)")):
        m = fin["metrics"][sc]
        rows.append([label, fmt(m["sharpe"], 2), pct(m["ann_return"]), pct(m["ann_vol"]), pct(m["max_dd"]), pct(m["es_5pct"], 2), fmt(m["exposure_mean"], 2), fmt(m["turnover_ann"], 1),
                     fmt(m["n_trades"]), fmt(m["costs_paid_total"], 3)])
    h.append(table(["Coûts", "Sharpe", "Rend. ann.", "Vol. ann.", "Drawdown max", "ES 5 % (barre)", "Exposition moy.", "Rotation ann.", "Transactions", "Coûts payés (Σ fractions)"], rows))
    h.append("<p class='mute'>Hypothèses : " + esc("; ".join(f"{k} : {v}" for k, v in rep["assumptions"].items())) + "</p>")
    h.append("<h2>3. Références simples (mêmes données, mêmes coûts de base)</h2>")
    rows = [["Stratégie validée", fmt(fin["metrics"]["base"]["sharpe"], 2), pct(fin["metrics"]["base"]["ann_return"]), pct(fin["metrics"]["base"]["max_dd"]), "—"]]
    for name, lab, p in (("passif", "Passif (acheter et garder, risque ciblé)", fin["vs_passive"]), ("regle_simple", "Règle de tendance simple (250 barres)", fin["vs_rule"]), ("cash", "Liquidités", None)):
        m = fin["references"][name]
        rows.append([lab, fmt(m["sharpe"], 2), pct(m["ann_return"]), pct(m["max_dd"]), (f"Δ Sharpe = {fmt(p['diff'], 2)}, p = {fmt(p['p_value'], 3)}" if p else "—")])
    h.append(table(["Stratégie", "Sharpe", "Rend. ann.", "Drawdown max", "Test apparié (stratégie − référence)"], rows))
    eq = fin["equal_risk"]
    h.append("<h3>À risque égal (passif ramené à la volatilité réalisée de la stratégie)</h3>" +
             table(["", "Rend. ann.", "Vol. ann.", "Sharpe", "Drawdown max", "ES 5 %"], [[k, pct(v["ann_return"]), pct(v["ann_vol"]), fmt(v["sharpe"], 2), pct(v["max_dd"]), pct(v["es_5pct"], 2)]
                                                                                for k, v in (("Stratégie", eq["strategy"]), ("Passif à volatilité égale", eq["passive_equal_vol"]))]) +
             f"<p class='mute'>{esc(eq['convention'])}</p>")
    net = (fin.get("monitor_reference") or {}).get("net_sample")
    if net:
        h.append("<h3>Courbe de capital simulée du test final (net de coûts de base)</h3>" + svg_lines({"stratégie": list(np.cumprod(1 + np.array(net)))}, title="capital cumulé (départ = 1)"))
    h.append("<h2>4. Discrimination et calibration, SÉPARÉES</h2><p class='mute'>Une AUC supérieure à 0,5 ne prouve pas que les probabilités soient bonnes : les deux sont mesurées à part.</p>")
    d, cal = fin["discrimination"], fin["calibration"]["calibration"]
    h.append(kv([("AUC (discrimination)", f"{fmt(d['auc'], 3)} · IC 95 % [{fmt(d['ci_low'], 3)} ; {fmt(d['ci_high'], 3)}] · p = {fmt(d['p_value'], 3)} · plus petite AUC détectable ≈ {fmt(d['mde_auc'], 3)}"),
                 ("PR-AUC", f"{fmt(fin['calibration']['discrimination']['pr_auc'], 3)} (référence sans information = fréquence de hausse {fmt(fin['calibration']['discrimination']['pr_auc_reference'], 3)})"),
                 ("Brier / référence", f"{fmt(cal['brier'], 5)} / {fmt(cal['brier_benchmark'], 5)} → skill {fmt(cal['brier_skill'], 4)}"),
                 ("Log-loss / référence", f"{fmt(cal['log_loss'], 5)} / {fmt(cal['log_loss_benchmark'], 5)} → gain {fmt(cal['log_loss_gain'], 5)} (p « mieux » = {fmt(cal['p_better'], 3)} ; p « pire » = {fmt(cal['p_worse'], 3)})"),
                 ("ECE (tranches fiables)", f"{fmt(cal['ece'], 4)} sur {cal['ece_reliable_bins']} tranche(s)"),
                 ("Pente de calibration", f"{fmt(cal['slope']['slope'], 2)} · IC [{fmt(cal['slope']['slope_ci'][0], 2)} ; {fmt(cal['slope']['slope_ci'][1], 2)}] (1 = parfaite)")]))
    h.append(svg_reliability(cal["reliability"]))
    rd, asy = fin["return_distribution"], fin["asymmetry"]
    h.append("<h2>5. Distribution des rendements et queues</h2>" + kv([("Couverture de l'intervalle 5–95 %", f"{pct(rd['coverage_90'])} (nominal 90 %)"), ("Gain de perte de quantile vs référence", fmt(rd.get("pinball_skill_mean"), 4)),
                                                                        ("Information de classement (Spearman)", fmt(rd.get("ic_spearman"), 3)),
                                                                        ("ES 5 % moyen — position longue / courte", f"{fmt(asy['es_long_mean'], 2)} / {fmt(asy['es_short_mean'], 2)} (en unités de volatilité ; la queue courte n'est pas l'opposé de la longue)")]))
    d = fin["dsr"]
    h.append("<h2>6. Incertitude, essais multiples et surajustement</h2>" + kv([
        ("Sharpe annualisé", f"{fmt(fin['sharpe']['sharpe'], 2)} · IC bootstrap par blocs [{fmt(fin['sharpe']['ci_low'], 2)} ; {fmt(fin['sharpe']['ci_high'], 2)}] · p = {fmt(fin['sharpe']['p_value'], 4)}"),
        ("Sharpe probabiliste vs 0", fmt(fin["psr_vs_zero"], 3)),
        ("Sharpe déflaté — méthode publiée", f"{fmt(d['publie']['dsr'], 3)} (SR0 = {fmt(d['publie']['sr0'], 4)}, variance transversale = {fmt(d['publie']['var_sr'], 6)}, N = {d['publie']['n_trials']})"),
        ("Sharpe déflaté — variante MAD (0.2.0)", f"{fmt(d['pragmatique_mad']['dsr'], 3)} (SR0 = {fmt(d['pragmatique_mad']['sr0'], 4)})"),
        ("Variante retenue pour la décision", f"{d['retenu']} (la plus exigeante)"),
        ("Multiplicité", f"{rep['multiplicity']['trials_logged']} essais journalisés · famille de {rep['multiplicity']['family_size']} hypothèse(s) · α {fmt(rep['multiplicity']['alpha'], 3)} → {fmt(rep['multiplicity']['alpha_effective'], 4)}"),
        ("PBO (développement)", fmt(rep["development"]["pbo"].get("pbo"), 2))]) +
        "<p class='mute'>Le Sharpe déflaté et le PBO contrôlent le biais de sélection ; ce ne sont pas des certificats de rentabilité. Hypothèses : essais indépendants, nombre d'essais effectifs ≤ nombre journalisé (choix prudent).</p>")
    pw = fin["power"]
    h.append("<h2>7. Puissance : que pouvait-on détecter ?</h2>" + kv([("Sharpe annualisé minimal détectable", fmt(pw["mde_sharpe_annual"], 2)), ("Sharpe « plausible » fixé à l'avance", fmt(pw["max_plausible_sharpe"], 2)),
                                                                         ("Barres nécessaires pour le détecter", fmt(pw["bars_needed_for_plausible_sharpe"])), ("Test suffisamment puissant", "oui" if pw["adequate"] else "NON")]) +
             "<p>" + esc("Un test insuffisamment puissant qui ne démontre rien ne prouve PAS l'absence d'avantage : le statut est alors « preuves insuffisantes », pas « aucun avantage ».") + "</p>")
    if fin.get("champion"):
        c = fin["champion"]
        h.append("<h2>8. Champion en place</h2>" + kv([("Re-validé sur le même test final", "confirmé" if c["confirmed"] else "NON confirmé"), ("Critères échoués", ", ".join(c["failed"]) or "aucun"),
                                                      ("p (candidat meilleur que le champion)", fmt(c["p_candidate_vs_champion"], 3))]))
    h.append("<h2>Limites (non couvert)</h2><ul>" + "".join(f"<li>{esc(x)}</li>" for x in rep["not_covered"]) + "</ul>")
    summary.update({"final": {"window": fin["window"], "sharpe": fin["sharpe"], "dsr": fin["dsr"], "power": fin["power"], "alpha_effective": fin["alpha_effective"], "metrics": fin["metrics"],
                              "discrimination": fin["discrimination"], "calibration": {k: v for k, v in cal.items() if k != "reliability"}}})
    return _finish_validation(out_dir, rep, h, summary)


def _finish_validation(out_dir, rep, h, summary):
    hp, _ = _write(out_dir, "validation_report", page("Rapport de validation", "".join(h), rep["study"], __version__), None)
    jp = pathlib.Path(out_dir) / "validation_summary.json"
    jp.write_text(json.dumps(to_jsonable(summary), ensure_ascii=False, indent=1), encoding="utf-8")
    return hp, jp


# ---------------------------------------------------------------------------
# D. Prédictions
# ---------------------------------------------------------------------------
def export_predictions(ledger, key: str, path) -> pathlib.Path:
    """`predictions.csv` : chaque prédiction du journal, avec son issue quand elle est connue (jointure par empreinte)."""
    preds = ledger.frame("prediction", key)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if preds.empty:
        pd.DataFrame().to_csv(path, index=False)
        return path
    df = preds.copy()
    if "expected_return_interval" in df.columns:
        iv = df["expected_return_interval"].apply(lambda v: v if isinstance(v, (list, tuple)) and len(v) == 2 else [np.nan, np.nan])
        df["return_q05"], df["return_q95"] = iv.str[0], iv.str[1]
        df = df.drop(columns=["expected_return_interval"])
    outs = ledger.frame("prediction_outcome", key)
    if len(outs):
        outs = outs.drop(columns=[c for c in ("seq", "ts_utc", "kind", "strategy_id", "hash", "asof") if c in outs.columns]).rename(columns={"prediction_hash": "hash"})
        df = df.merge(outs.add_prefix("outcome_").rename(columns={"outcome_hash": "hash"}), on="hash", how="left")
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# E. Rapport de suivi
# ---------------------------------------------------------------------------
def monitoring_report(board: dict, out_dir) -> tuple[pathlib.Path, pathlib.Path]:
    """Prédictions contre issues réelles, erreurs, dégradation, changements de régime, décisions de réentraînement (à partir de `health_board`)."""
    b, hl = board, board["health"]
    kind = {"confirmed": "ok", "unconfirmed": "warn", "degraded": "bad", "no_champion": "info"}[b["state"]]
    label = {"confirmed": "champion confirmé", "unconfirmed": "champion NON confirmé : prédictions signalées, positions à plat", "degraded": "champion DÉGRADÉ",
             "no_champion": "aucun champion : aucune prédiction émise (situation normale)"}[b["state"]]
    h = [banner(f"<b>État : {esc(label)}</b> · santé : {esc(hl.get('status'))}", kind)]
    p = b["predictions"]
    h.append(kpis([("Émises", fmt(p["issued"]), "prédictions"), ("Résolues", fmt(p["resolved"]), "issue connue"), ("En attente", fmt(p["pending"]), "échéance future : normal"),
                   ("Manquantes", fmt(p["missing"]), "problème de données" if p["missing"] else "aucune")]))
    if b["champion"]:
        c, lv = b["champion"], b["last_validation"]
        h.append("<h2>Champion</h2>" + kv([("Version", c["version_id"]), ("Méthode", c["method"]), ("Empreinte de l'artefact", raw(f"<code>{esc(c['artifact_sha256'])}</code>")), ("Empreinte du protocole", raw(f"<code>{esc(c['protocol_hash'])}</code>")),
                                           ("Promu le", c["promoted_at"]), ("Dernier entraînement", b["last_training"]), ("Dernière validation", f"{lv['status']} · test final {lv['window']['start'][:10]} → {lv['window']['end'][:10]}"),
                                           ("Prochaine revue périodique", (b["next_review"] or "—")[:10])]))
    rec = b.get("recent", {})
    if rec.get("calibration"):
        c = rec["calibration"]
        h.append("<h2>Calibration récente (prédictions résolues)</h2>" + kv([("Observations", c["n"]), ("Brier moyen", fmt(c["brier"], 5)), ("Log-loss moyenne", fmt(c["log_loss"], 5)),
                                                                              ("Couverture de l'intervalle", f"{pct(c['interval_coverage'])} (nominal {pct(c['nominal_coverage'], 0)})")]))
    if rec.get("net_performance"):
        h.append("<h2>Performance nette simulée récente</h2>" + kv([(k, fmt(v, 4) if isinstance(v, (int, float)) else str(v)) for k, v in rec["net_performance"].items() if not isinstance(v, (list, dict))]))
    if rec.get("costs"):
        h.append(kv([("Coût simulé moyen par décision", fmt(rec["costs"]["mean_simulated_cost"], 6)), ("Coût simulé cumulé", fmt(rec["costs"]["total_simulated_cost"], 5))]))
    h.append("<h2>Dérives</h2>")
    dr, cu, dg = hl.get("drift") or {}, hl.get("cusum") or {}, hl.get("degradation") or {}
    h.append(kv([("Variables", f"{dr.get('level', 'indisponible')} ({dr.get('n_flagged', '—')}/{dr.get('n_features', '—')} variables)" if dr.get("available") else "indisponible"),
                 ("CUSUM (qualité des probabilités)", ("ALERTE" if cu.get("alarm") else "pas d'alerte") if cu.get("available") else f"non disponible : {cu.get('reason', '')}"),
                 ("Dégradation (test récent)", ("DÉGRADÉ" if dg.get("degraded") else "non") if dg else "non évaluable")]))
    h.append("<h2>Alertes et recommandation</h2>" + ("<ul>" + "".join(f"<li>{esc(x)}</li>" for x in b["alerts"]) + "</ul>" if b["alerts"] else "<p>Aucune alerte. <span class='mute'>Ce qui ne prouve pas que le modèle fonctionne encore.</span></p>") +
             f"<p>Réentraînement conseillé : <b>{'oui' if hl.get('should_retrain') else 'non'}</b> — {esc('; '.join(hl.get('reasons', [])))}</p>")
    h.append("<p class='mute'>Lecture : un délai de plusieurs mois pour détecter une perte d'avantage est une limite d'INFORMATION des prédictions quotidiennes binaires, pas un réglage à resserrer (voir le rapport de simulation).</p>")
    return _write(out_dir, "monitoring_report", page("Rapport de suivi", "".join(h), b["key"], __version__), {"board": b})


# ---------------------------------------------------------------------------
# Simulation de Monte-Carlo
# ---------------------------------------------------------------------------
def montecarlo_report(summary: dict, out_dir) -> pathlib.Path:
    """Ce que le PROTOCOLE fait sur des mondes simulés : fausses promotions, détection, délais, avec intervalles exacts."""
    sc = summary["scenarios"]
    h = [banner("<b>Ce rapport décrit le comportement du protocole sur des mondes SYNTHÉTIQUES</b>, pas des marchés réels. " + esc(" ".join(summary["limits"])), "warn")]
    h.append(kv([("Code ayant produit les enregistrements", summary.get("records_code_fingerprint") or summary["code_fingerprint"]), ("Protocole", summary["protocol_code_version"]),
                 ("Graines", f"consécutives à partir de {summary['seed0']} : aucune sélection de graine ; toutes les exécutions, y compris les erreurs, sont comptées"),
                 ("Test final", f"{summary['final_test_bars']} barres"), ("Générateur", summary["generator"])]))
    names_fp = [n for n, r in sc.items() if r["truth"] in ("no_effect", "effect_lost")]
    h.append("<h2>1. Fausses promotions (aucun avantage réel au moment du test)</h2>")
    h.append(svg_bars([sc[n]["title"] for n in names_fp], [100 * sc[n]["promote_rate"]["ci95"][1] for n in names_fp], 760, 40 + 34 * len(names_fp),
                      "borne SUPÉRIEURE à 95 % du taux de fausse promotion (%)", "{:.2f} %"))
    h.append(table(["Scénario", "Mondes", "Promotions", "Taux", "IC 95 % exact", "Test final ouvert", "Statuts"],
                   [[sc[n]["title"], sc[n]["n_worlds"], sc[n]["promote_rate"]["k"], pct(sc[n]["promote_rate"]["rate"], 2), f"[{100 * sc[n]['promote_rate']['ci95'][0]:.2f} ; {100 * sc[n]['promote_rate']['ci95'][1]:.2f}] %",
                     pct(sc[n]["final_test_opened_rate"]["rate"], 0), ", ".join(f"{k} {v}" for k, v in sc[n]["status_counts"].items() if v)] for n in names_fp]))
    nz = sc.get("null")
    if nz:
        h.append(f"<p><b>Justification du nombre de mondes.</b> Avec 0 événement, la borne supérieure exacte à 95 % vaut 1 − 0,05<sup>1/n</sup> : il faut {nz['worlds_needed_for_1pct_bound_with_zero_events']} mondes pour la garantir sous 1 %. "
                 f"Le scénario « aucun signal » en compte {nz['n_worlds']} → borne {100 * nz['promote_rate']['ci95'][1]:.2f} %. Les autres scénarios (80 à 300 mondes) donnent des bornes plus larges, indiquées ci-dessus : "
                 "elles ne démontrent pas l'absence de fausse promotion, elles la bornent.</p>")
    names_pw = [n for n, r in sc.items() if r["truth"] == "effect" and "monitoring" not in r and n != "costs_underestimated"]
    h.append("<h2>2. Détection d'un avantage réel (puissance)</h2>")
    h.append(table(["Scénario", "Mondes", "Promus", "Taux", "IC 95 % exact", "Critères les plus bloquants (test ouvert, non promu)"],
                   [[sc[n]["title"], sc[n]["n_worlds"], sc[n]["promote_rate"]["k"], pct(sc[n]["promote_rate"]["rate"], 1), f"[{100 * sc[n]['promote_rate']['ci95'][0]:.1f} ; {100 * sc[n]['promote_rate']['ci95'][1]:.1f}] %",
                     ", ".join(f"{k} ({v})" for k, v in list(sc[n]["blocking_criteria_among_opened_not_promoted"].items())[:3])] for n in names_pw]))
    h.append("<p><b>Lecture honnête :</b> le protocole est CONSERVATEUR. Pour un signal très fort (≈ Sharpe 4) il ne promeut qu'une partie des mondes avec un test final de "
             f"{summary['final_test_bars']} barres ; pour un signal faible ou moyen il ne conclut presque jamais. C'est le prix d'un taux de fausses promotions quasi nul : "
             "ce compromis est un CHOIX (longueur du test final, critères), pas une fatalité. Changer ces seuils après avoir vu des résultats crée une nouvelle version du protocole.</p>")
    if "costs_underestimated" in sc:
        c = sc["costs_underestimated"]
        be = c.get("breakeven_cost_multiple_of_promoted")
        h.append("<h2>3. Coûts réels sous-estimés</h2>" + kv([("Coûts réels / coûts modélisés", "×8 (le protocole teste ×2 et ×3)"),
                                                              ("Promotions « dangereuses » (Sharpe réel ≤ 0)", f"{c['unsafe_promotions_true_net_sharpe_le_0']['k']} / {c['unsafe_promotions_true_net_sharpe_le_0']['n']}"),
                                                              ("Multiple de coûts supporté par les modèles promus (médiane / min)", f"×{fmt(be['median'], 0)} / ×{fmt(be['min'], 0)}" if be else "—")]) +
                 "<p class='mute'>Un signal assez fort pour être promu supporte de forts surcoûts ; ce résultat ne dit rien d'un avantage marginal, que le protocole ne promeut pas.</p>")
    names_m = [n for n, r in sc.items() if "monitoring" in r]
    if names_m:
        rows = []
        for n in names_m:
            m = sc[n]["monitoring"]
            d = m["delay_bars"]
            rows.append([sc[n]["title"], m["n_promoted_with_monitor"], f"{m['alarm_rate']['k']}/{m['alarm_rate']['n']}" + f" ({pct(m['alarm_rate']['rate'], 0)})",
                         f"{d['median']:.0f} [{d['p25']:.0f} ; {d['p75']:.0f}]" if d else "—", f"{m['relationship_drift_flag_rate']['k']}/{m['relationship_drift_flag_rate']['n']}",
                         f"{m['net_deterioration_flag_rate']['k']}/{m['net_deterioration_flag_rate']['n']}"])
        h.append("<h2>4. Suivi après la promotion (500 barres)</h2>" + table(["Scénario", "Promus suivis", "Alarmes CUSUM", "Délai médian [Q1 ; Q3] (barres)", "Dérive de relation", "Rendement net dégradé"], rows) +
                 "<p>Quand l'avantage persiste, la CUSUM donne des fausses alarmes à environ 11 % sur 500 barres (son niveau nominal, 5 %, vaut pour un horizon de 250 barres). Quand l'avantage disparaît ou s'inverse, "
                 "le délai médian est de <b>plusieurs mois</b>. Une banque de CUSUM à plusieurs échelles et une CUSUM sur les rendements nets ont été essayées et ne détectaient pas plus vite : le rapport signal/bruit d'une "
                 "prédiction binaire quotidienne est faible, même après une inversion complète de la relation. Les tests par fenêtre (dérive de relation, rendement net) confirment à la fin de la période.</p>")
    h.append("<h2>Ce que ce rapport ne dit pas</h2><ul><li>Rien sur des marchés réels : les rendements réels ont des structures (régimes, microstructure, corrélations) absentes de ce générateur.</li>"
             "<li>Un seul actif : la multiplicité entre actifs corrélés n'est pas simulée.</li><li>Une politique allégée (régression logistique et arbres extrêmement aléatoires, sans gradient boosting).</li>"
             "<li>Des taux conditionnés au générateur : la robustesse à d'autres lois est testée seulement par les scénarios listés.</li></ul>")
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "montecarlo_report.html"
    p.write_text(page("Simulation de Monte-Carlo du protocole", "".join(h), "fausses promotions · puissance · délais de détection", __version__), encoding="utf-8")
    return p
