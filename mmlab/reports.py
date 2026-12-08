"""Rapports de la séance : `training_report` (ce que le modèle a appris) et `validation_report` (ce qui est démontré, et ce qui ne l'est pas).

Principe éditorial hérité de la 0.3.0 : un rapport dit d'abord CE QUI EST ÉTABLI et CE QUI NE L'EST PAS. Il montre toujours l'incertitude,
les coûts, les références et les périodes d'échec, y compris quand les résultats sont mauvais.

Nouveauté 0.4.0 : les COURBES D'APPRENTISSAGE sont toujours produites, que le modèle trouve un avantage de direction ou non :
  * perte d'entraînement et de validation à chaque palier de rounds (direction) ;
  * R² de la volatilité à chaque palier (la tête qui a presque toujours quelque chose à apprendre) ;
  * compétence hors échantillon selon la quantité de données vues (plis glissants successifs) ;
  * trajectoire d'une séance à l'autre.
Une courbe plate se lit « il n'y a rien de généralisable à apprendre ici avec ces données », pas « rien ne s'est passé ».

Les fichiers sont lus par l'interface : l'entête JSON (`validation_summary.json`, `training_report.json`) et la géométrie des SVG sont un contrat.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

from . import __version__
from .cost_models import NOT_COVERED
from .protocol import CRITERIA_LABELS
from .registry import to_jsonable
from .report_html import STATUS_TEXT, badge, banner, criterion, esc, fmt, kpis, kv, page, pct, raw, svg_bars, svg_lines, svg_reliability, table

STATUS_FR = {"PROMOTE": "Modèle confirmé", "KEEP_CHAMPION": "Modèle en place conservé", "NO_CHAMPION": "Aucun modèle entraîné",
             "INSUFFICIENT_EVIDENCE": "Modèle appris et conservé — avantage non démontré"}


def _write_json(path: pathlib.Path, obj) -> pathlib.Path:
    path.write_text(json.dumps(to_jsonable(obj), ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def _section(title: str, body: str) -> str:
    return f"<h2>{esc(title)}</h2>{body}"



def _minimal_reports(res: dict, out_dir: pathlib.Path, html_name: str, json_name: str, title: str) -> tuple[pathlib.Path, pathlib.Path]:
    """Rapport quand l'entraînement n'a PAS pu avoir lieu (pas assez de données) : on explique, on ne plante pas."""
    pan = res.get("panel") or {}
    h = [banner(f"<b>{esc(STATUS_FR.get(res.get('status', 'NO_CHAMPION'), res.get('status', '')))}</b> — {esc(res.get('explanation', ''))}", "warn")]
    if res.get("reasons"):
        h.append("<ul>" + "".join(f"<li>{esc(r)}</li>" for r in res["reasons"]) + "</ul>")
    if pan:
        h.append(_section("Ce que contient le dépôt de données", kpis([("Marchés utilisables", fmt(pan.get("n_assets")), f"{len(pan.get('skipped') or [])} écarté(s)"), ("Observations (marché × jour)", fmt(pan.get("n_rows")), ""),
                                                                       ("Dates communes", fmt(pan.get("n_dates")), "il en faut environ 400"), ("Période", f"{pan.get('start', '—')} → {pan.get('end', '—')}", "")])))
        if pan.get("skipped"):
            h.append(_section("Marchés écartés", table(["Marché", "Raison"], [[s["symbol"], s["reason"]] for s in pan["skipped"]])))
    h.append(_section("Que faire", "<ul><li>Ajouter des marchés au dépôt (le modèle commun apprend d'autant mieux qu'il en voit beaucoup) ou de l'historique plus long.</li>"
                      "<li>Vérifier le rapport d'audit des données de chaque marché (onglet Données de l'application).</li>"
                      "<li>Il faut environ 400 dates communes de bougies exploitables, après une centaine de barres d'échauffement par marché.</li></ul>"))
    hp = out_dir / html_name
    hp.write_text(page(title, "".join(h), f"{res.get('key', '')} · focus {res.get('focus', '')}", __version__), encoding="utf-8")
    summary = {"status": res.get("status", "NO_CHAMPION"), "explanation": res.get("explanation", ""), "reasons": res.get("reasons", []), "final_test_opened": False, "criteria": [],
               "key": res.get("key"), "focus": res.get("focus"), "panel": pan, "development": {}}
    return hp, _write_json(out_dir / json_name, summary)

# ---------------------------------------------------------------------------------------------------------------------
# Courbes d'apprentissage (SVG lus aussi par l'interface)
# ---------------------------------------------------------------------------------------------------------------------
def learning_charts(res: dict) -> list[str]:
    cur = res["learning"]["curves"]
    out = []
    d, v = cur.get("dir") or {}, cur.get("vol") or {}
    if d.get("rounds"):
        base = d["base_loss"]
        rel = lambda xs: [100.0 * (x / base - 1.0) for x in xs]  # noqa: E731
        out.append(svg_lines({"Entraînement": rel(d["train_loss"]), "Validation": rel(d["val_loss"])},
                             title="Direction : perte d'entraînement et de validation, écart à la fréquence de hausse (%) — paliers de rounds"))
        out.append(svg_lines({"AUC de validation − 0,5 (points de %)": [100.0 * (x - 0.5) for x in d["val_auc"]]},
                             title="Direction : compétence hors échantillon, AUC − 0,5 (points de %) — paliers de rounds"))
    if v.get("rounds"):
        pers = v.get("persistence_r2")
        series = {"Entraînement": [100.0 * x for x in v["train_r2"]], "Validation": [100.0 * x for x in v["val_r2"]]}
        if pers is not None and np.isfinite(_num(pers)):
            series["Persistance naïve"] = [100.0 * pers] * len(v["rounds"])
        out.append(svg_lines(series, title="Volatilité : R² au fil des rounds (%) — ce que le modèle apprend de l'agitation du marché"))
    folds = res["learning"].get("folds") or []
    if len(folds) >= 2:
        names = list(folds[0]["auc"])
        out.append(svg_lines({n: [100.0 * (f["auc"][n] - 0.5) for f in folds] for n in names},
                             title="Direction : AUC − 0,5 (points de %) selon la quantité de données vues — plis glissants successifs"))
        if all(f.get("vol_r2") is not None for f in folds):
            out.append(svg_lines({"Volatilité R² (%)": [100.0 * f["vol_r2"] for f in folds]}, title="Volatilité : R² (%) selon la quantité de données vues — plis glissants successifs"))
    hist = res["learning"].get("history") or []
    if len(hist) >= 2:
        s = {"Volatilité R² (%)": [100.0 * h["vol_r2"] if h.get("vol_r2") is not None else float("nan") for h in hist],
             "Direction : AUC hors pli − 0,5 (points de %)": [100.0 * (h["dir_oos_auc"] - 0.5) if h.get("dir_oos_auc") is not None else float("nan") for h in hist]}
        out.append(svg_lines(s, title="Apprentissage d'une séance à l'autre (une séance = un entraînement, le panel grandit)"))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Rapport d'apprentissage
# ---------------------------------------------------------------------------------------------------------------------
def training_report(res: dict, out_dir) -> tuple[pathlib.Path, pathlib.Path]:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if "learning" not in res:  # entraînement impossible (NO_CHAMPION) : rapport explicatif minimal
        return _minimal_reports(res, out_dir, "training_report.html", "training_report.json", "Rapport d'apprentissage du modèle commun")
    pan, mod, spl, lrn, dev = res["panel"], res.get("model") or {}, res.get("splits") or {}, res["learning"], res["development"]
    cur, learned = lrn["curves"], lrn["learned"]
    h = [banner(esc(res["explanation"]), "ok" if res["status"] == "PROMOTE" else "info")]
    h.append(kpis([("Marchés dans le modèle", fmt(pan["n_assets"]), f"{len(pan.get('skipped') or [])} écarté(s)"), ("Observations (actif × jour)", fmt(pan["n_rows"]), f"{pan['start']} → {pan['end']}"),
                   ("Volatilité apprise (R²)", fmt(learned["vol_r2_best"], 2), f"persistance naïve : {fmt(learned['vol_persistence_r2'], 2)}"),
                   ("Direction, AUC hors pli", fmt(learned["direction_oos_auc"], 3), "0,5 = hasard"), ("Candidat retenu", str(mod.get("selected", "—")), "règle de l'écart-type")]))
    h.append(_section("1. Ce que le modèle apprend (courbes d'apprentissage)",
                      "<p>Chaque courbe est mesurée sur des données que le modèle n'a pas vues pendant l'ajustement. Une courbe de validation qui reste à plat n'est pas une courbe absente : elle dit que "
                      "ces données ne contiennent rien de généralisable pour cette tâche. Le modèle est conservé dans tous les cas.</p>" + "".join(learning_charts(res))))
    # têtes
    d, v, lin = cur.get("dir") or {}, cur.get("vol") or {}, cur.get("lin") or {}
    rows = [["Direction — régression logistique", f"C = {fmt(lin.get('best_C'))}", fmt(min(lin["val_loss"]), 5) if lin.get("val_loss") else "—", f"référence {fmt(lin.get('base_loss'), 5)}"],
            ["Direction — arbres (gradient boosting)", f"{d.get('best_round', '—')} rounds", fmt(min(d["val_loss"]), 5) if d.get("val_loss") else "—",
             "a appris au-delà de la référence" if d.get("learned") else "rien de généralisable au-delà de la fréquence de hausse : modèle volontairement très court"],
            ["Volatilité — arbres", f"{v.get('best_round', '—')} rounds", f"R² {fmt(max(v['val_r2']), 3)}" if v.get("val_r2") else "—",
             "au-dessus de la persistance naïve" if v.get("learned") and learned["vol_r2_best"] and learned["vol_persistence_r2"] is not None and learned["vol_r2_best"] > learned["vol_persistence_r2"] else "comparable à la persistance naïve"]]
    h.append(_section("2. Les trois têtes du modèle", table(["Tête", "Réglage retenu", "Meilleure validation (perte, ou R² pour la volatilité)", "Lecture"], rows)))
    # fenêtres
    dt = spl.get("dates") or {}
    h.append(_section("3. Fenêtres temporelles (communes à tous les marchés)", kv([("Ajustement", " → ".join(dt.get("fit", ["", ""]))), ("Calibration", " → ".join(dt.get("cal", ["", ""]))),
                                                                           ("Test final verrouillé", " → ".join(dt.get("final", ["", ""])) or "—"), ("Purge entre fenêtres", f"{spl.get('purge', '—')} barres"),
                                                                           ("Lignes ajustement / calibration / final", f"{fmt(spl.get('n_fit_rows'))} / {fmt(spl.get('n_cal_rows'))} / {fmt(spl.get('n_final_rows'))}")]) +
                      ("<ul>" + "".join(f"<li>{esc(n)}</li>" for n in spl.get("notes", [])) + "</ul>" if spl.get("notes") else "")))
    # candidats
    cands = dev.get("candidates") or {}
    if cands:
        rows = [[c, fmt(x["auc"]), f"{fmt(x['auc_ci'][0])} – {fmt(x['auc_ci'][1])}", fmt(x["p_value"], 3), fmt(x["log_loss_gain"], 5), fmt(x["sharpe"], 2)] for c, x in cands.items()]
        h.append(_section("4. Candidats comparés hors pli (validation glissante)", table(["Candidat", "AUC", "IC 95 % (blocs de dates)", "p (AUC ≤ 0,5)", "Gain de perte vs fréquence", "Sharpe net"], rows) +
                          f"<p>Retenu : <b>{esc(dev['selection']['chosen'])}</b> — {esc(dev['selection']['rule'])}. Chaque candidat est un essai COMPTÉ pour le Sharpe déflaté.</p>"))
    folds = lrn.get("folds") or []
    if folds:
        h.append(_section("5. Plis de validation glissante", table(["Pli", "Période testée", "Lignes d'ajustement", "Lignes testées", "AUC logit", "AUC arbres", "AUC moyenne", "R² volatilité"],
                                                              [[f["fold"], f"{f['start']} → {f['end']}", fmt(f["n_fit"]), fmt(f["n_test"]), fmt(f["auc"].get("logit")), fmt(f["auc"].get("gbm")), fmt(f["auc"].get("avg")),
                                                                fmt(f["vol_r2"], 3)] for f in folds])))
    imp = lrn.get("importance") or []
    if imp:
        h.append(_section("6. Variables les plus utiles (baisse d'AUC quand on les brouille)", svg_bars([r["feature"] for r in imp[:10]], [max(r["mean"], 0.0) for r in imp[:10]], title="Importance par permutation", fmt_="{:.4f}") +
                          "<p class='mute'>Mesure descriptive : une variable « utile » pour un modèle sans avantage démontré n'est pas un signal.</p>"))
    assets = pan.get("assets") or {}
    arows = [[s, fmt(i["n_bars"]), fmt(i["n_rows"]), i["first"], i["last"]] for s, i in sorted(assets.items())]
    h.append(_section(f"7. Marchés du modèle ({len(assets)})", table(["Marché", "Barres", "Observations", "Première date", "Dernière date"], arows)))
    if pan.get("skipped"):
        h.append(_section("Marchés écartés", table(["Marché", "Raison"], [[s["symbol"], s["reason"]] for s in pan["skipped"]])))
    h.append(_section("8. Limites", "<ul>" + "".join(f"<li>{esc(x)}</li>" for x in [
        "Le panel ne contient que des marchés encore cotés au moment du téléchargement : les marchés disparus manquent (biais du survivant), ce qui peut embellir les résultats.",
        "Les marchés d'une même classe bougent ensemble : les observations indépendantes sont les DATES, pas les lignes (actif, date). Toutes les incertitudes sont calculées par blocs de dates.",
        *NOT_COVERED]) + "</ul>"))
    html = page("Rapport d'apprentissage du modèle commun", "".join(h), f"{res['key']} · focus {res['focus']}", __version__)
    hp = out_dir / "training_report.html"
    hp.write_text(html, encoding="utf-8")
    sel = mod.get("selected")
    weights = {"logit": 0.5, "gbm": 0.5} if sel == "avg" else ({sel: 1.0} if sel else {})
    summary = {"status": res["status"], "explanation": res["explanation"], "key": res["key"], "focus": res["focus"], "panel": pan, "model": mod, "splits": spl, "learning": lrn,
               "development": {"candidates": {c: {"auc": x["auc"], "auc_ci": x["auc_ci"], "log_loss_gain": x["log_loss_gain"], "sharpe": x["sharpe"]} for c, x in cands.items()},
                               "selection": dev.get("selection"), "screening": dev.get("screening"), "feature_importance": {sel: {"features": imp}} if sel and imp else {},
                               "ensemble_weights": {"final": weights}, "seconds": dev.get("seconds"), "trials_logged": dev.get("trials_logged")}}
    return hp, _write_json(out_dir / "training_report.json", summary)


# ---------------------------------------------------------------------------------------------------------------------
# Rapport de validation
# ---------------------------------------------------------------------------------------------------------------------
def validation_report(res: dict, out_dir) -> tuple[pathlib.Path, pathlib.Path]:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if "learning" not in res:
        return _minimal_reports(res, out_dir, "validation_report.html", "validation_summary.json", "Rapport de validation du modèle commun")
    fin, crit, dev, lrn = res.get("final"), res.get("criteria") or [], res["development"], res["learning"]
    status = res["status"]
    h = [banner(f"<b>{esc(STATUS_FR.get(status, status))}</b> — {esc(res['explanation'])}", "ok" if status == "PROMOTE" else "warn")]
    if res.get("reasons"):
        h.append("<ul>" + "".join(f"<li>{esc(r)}</li>" for r in res["reasons"]) + "</ul>")
    h.append(f"<p class='mute'>{esc(STATUS_TEXT.get(status, status))}</p>")
    # 1. apprentissage d'abord : c'est ce que le modèle sait faire, avant toute question de preuve
    h.append(_section("1. Ce que le modèle a appris", "<p>Courbes mesurées hors échantillon. Elles existent même lorsqu'aucun avantage de direction n'est démontré.</p>" + "".join(learning_charts(res))))
    # 2. développement
    scr = dev.get("screening") or {}
    cands = dev.get("candidates") or {}
    if cands:
        h.append(_section("2. Développement : criblage avant d'ouvrir le test final", kv([("AUC hors pli du candidat retenu", fmt(scr.get("auc"))), ("p (AUC ≤ 0,5)", fmt(scr.get("p_value"), 3)),
                                                                                      ("Seuil de criblage (large)", fmt(scr.get("alpha"), 2)), ("Test final", raw("<b>ouvert</b>") if res.get("final_test_opened") else raw("<b>fermé</b> : aucune direction au-dessus du hasard hors pli, la fenêtre finale reste intacte"))]) +
                          "<p class='mute'>Le criblage ne décide pas si le modèle existe — il est toujours conservé —, seulement s'il vaut la peine de consulter la fenêtre finale, qui ne se consulte pas à volonté.</p>"))
    # 3. test final
    if fin:
        disc, cal, ret, sh = fin["discrimination"], fin["calibration"], fin["returns"], fin["sharpe"]
        h.append(_section("3. Test final verrouillé", kpis([("Fenêtre", f"{fin['window'][0]} → {fin['window'][1]}", f"{fmt(fin['n_dates'])} dates · {fmt(fin['n_assets'])} marchés"),
                                                           ("AUC", fmt(disc["auc"]), f"IC 95 % {fmt(disc['ci_low'])} – {fmt(disc['ci_high'])}"), ("Gain de Brier", fmt(cal["brier_skill"]), f"ECE {fmt(cal['ece'])}"),
                                                           ("Sharpe net annualisé", fmt(sh["sharpe"], 2), f"IC 95 % {fmt(sh['ci_low'], 2)} – {fmt(sh['ci_high'], 2)}"),
                                                           ("Couverture 5–95 %", pct(ret["coverage"]), "nominal 90 %")])))
        rel = svg_reliability(cal.get("reliability") or [], title="Courbe de fiabilité (test final)")
        daily, pas, rule = fin["daily"]["net"], fin["daily"].get("passive"), fin["daily"].get("rule")
        eq = {"Stratégie nette": list(np.cumprod(1.0 + np.nan_to_num(daily)))}
        if pas:
            eq["Passif à risque ciblé"] = list(np.cumprod(1.0 + np.nan_to_num(pas)))
        if rule:
            eq["Règle de tendance"] = list(np.cumprod(1.0 + np.nan_to_num(rule)))
        h.append(rel + svg_lines(eq, title="Capital cumulé du test final (base 1, après coûts)"))
        cost_rows = [[{"base": "Coûts de base", "adverse": "Coûts doublés", "stress": "Coûts triplés"}[k], fmt(c["sharpe"], 2), fmt(c["mean_bar"], 5)] for k, c in fin["costs"].items()]
        h.append(table(["Scénario", "Sharpe net annualisé", "Rendement moyen par jour"], cost_rows))
        h.append(_section("4. Références", kv([("Passif à risque ciblé — Sharpe", fmt(fin["passive"]["sharpe"], 2)), ("Règle de tendance — Sharpe", fmt(fin["rule"]["sharpe"], 2)),
                                           ("Écart de Sharpe vs passif (IC / p)", f"{fmt(fin['paired']['passive'].get('diff'), 2)} / p = {fmt(fin['paired']['passive'].get('p_value'), 3)}"),
                                           ("Écart de Sharpe vs règle (IC / p)", f"{fmt(fin['paired']['rule'].get('diff'), 2)} / p = {fmt(fin['paired']['rule'].get('p_value'), 3)}"),
                                           ("Rotation moyenne par jour", pct(sh["turnover"])), ("Part du temps investi", pct(sh["share_in_market"])), ("Déficit attendu 5 % (stratégie / passif)", f"{pct(fin['risk']['es5'])} / {pct(fin['risk']['es5_passive'])}"),
                                           ("Perte maximale", pct(fin["risk"]["max_drawdown"]))])))
        h.append(_section("5. Les douze critères préétablis", "".join(criterion(c) for c in crit)))
        pw = fin["power"]
        h.append(_section("6. Puissance : que pouvait-on détecter ?", kv([("Sharpe annualisé minimal détectable", fmt(pw["mde_sharpe_annual"], 2)), ("AUC minimale détectable", fmt(pw["mde_auc"], 3)), ("Dates effectives", fmt(pw["n_eff"], 0)),
                                                                        ("Test suffisamment puissant", "oui" if pw["adequate"] else "NON")]) +
                          "<p>Un test insuffisamment puissant qui ne démontre rien ne prouve PAS l'absence d'avantage.</p>"))
        dsr = fin.get("dsr") or {}
        h.append(_section("7. Multiplicité des essais", kv([("Sharpe déflaté (DSR)", fmt(dsr.get("dsr"), 3)), ("Essais journalisés (candidats, toutes séances)", fmt(dsr.get("n_trials"))),
                                                         ("Consultations chevauchantes de la fenêtre finale", fmt(res.get("n_looks"))), ("Niveau α effectif", fmt(fin.get("alpha_effective"), 4))])))
        pa = fin.get("per_asset") or []
        if pa:
            focus = res["focus"]
            top = pa[:8] + [r for r in pa[8:] if r["symbol"] == focus]
            h.append(_section("8. Par marché (test final)", table(["Marché", "Lignes", "AUC", "Rendement net moyen/jour"], [[("► " if r["symbol"] == focus else "") + r["symbol"], fmt(r["n"]), fmt(r["auc"]), fmt(r["net_mean_bar"], 5)] for r in top]) +
                              f"<p class='mute'>{fmt((fin.get('breadth') or {}).get('share_auc_above_half'), 2)} des marchés ont une AUC au-dessus de 0,5. Un avantage concentré sur un seul marché n'est pas un avantage du modèle commun.</p>"))
    else:
        h.append(_section("3. Test final", "<p>Fenêtre finale <b>non consultée</b>. Elle reste disponible, intacte, pour une prochaine tentative : une consultation par modèle, journalisée.</p>"))
    if res.get("champion"):
        c = res["champion"]
        h.append(_section("Modèle précédemment en place", kv([("Re-validé sur cette fenêtre finale", "oui" if c.get("revalidated") else "non (fenêtre non ouverte)"), ("Confirmé", "oui" if c.get("confirmed") else "non"),
                                                              ("Critères échoués", ", ".join(c.get("failed") or []) or "aucun")])))
    h.append(_section("Limites (non couvert)", "<ul>" + "".join(f"<li>{esc(x)}</li>" for x in [
        "Marchés encore cotés au moment du téléchargement seulement (biais du survivant).", "Simulation uniquement : aucun ordre réel, aucune garantie de résultat.", *NOT_COVERED]) + "</ul>"))
    hp = out_dir / "validation_report.html"
    hp.write_text(page("Rapport de validation du modèle commun", "".join(h), f"{res['key']} · focus {res['focus']}", __version__), encoding="utf-8")
    summary: dict = {"status": status, "explanation": res["explanation"], "reasons": res.get("reasons", []), "final_test_opened": bool(res.get("final_test_opened")), "criteria": crit,
                     "key": res["key"], "focus": res["focus"], "version_id": res.get("version_id"), "development": {"candidates": cands, "selection": dev.get("selection"), "screening": scr},
                     "learning": {"learned": lrn["learned"], "folds": lrn["folds"], "history": lrn["history"]}}
    if fin:
        blocks = [b["sharpe"] for b in fin.get("blocks", [])]
        summary["final"] = {"window": fin["window"], "sharpe": fin["sharpe"], "dsr": fin.get("dsr"), "power": fin["power"], "alpha_effective": fin.get("alpha_effective"),
                            "discrimination": fin["discrimination"], "calibration": {k: v for k, v in fin["calibration"].items() if k != "reliability"},
                            "returns": fin["returns"], "stability": fin.get("stability"), "risk": fin.get("risk"), "per_asset": fin.get("per_asset", [])[:25],
                            "metrics": {"base": {"sharpe": fin["costs"]["base"]["sharpe"], "n_obs": fin["sharpe"]["n_obs"], "subperiods": {"block_sharpes": blocks}},
                                        "adverse": {"sharpe": fin["costs"]["adverse"]["sharpe"]}, "stress": {"sharpe": fin["costs"]["stress"]["sharpe"]}}}
    return hp, _write_json(out_dir / "validation_summary.json", summary)
