"""Rapport d'audit de données : un rapport PAR jeu de données, produit avant toute étude.

Il répond à six questions, dans cet ordre :
  1. D'où viennent ces données, sous quelles conditions, et peut-on les reconstruire à l'identique ? (provenance, SHA-256)
  2. Sont-elles complètes et cohérentes ? (trous, doublons, valeurs manquantes, incohérences, extrêmes)
  3. Étaient-elles CONNUES au moment où une décision aurait été prise ? (fuseau, heure de clôture, latence, ajustements rétroactifs)
  4. L'univers est-il biaisé ? (actifs disparus, séries arrêtées sans sortie enregistrée)
  5. Quels coûts suppose-t-on, et que ne modélise-t-on pas ?
  6. Cette histoire suffit-elle à CONCLURE ? (observations pour le protocole, plus petit avantage détectable)

Un jeu de données SYNTHÉTIQUE est signalé comme tel : il ne prouve rien sur les marchés réels.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from .. import __version__
from ..cost_models import NOT_COVERED
from ..data import Dataset
from ..report_html import badge, banner, esc, fmt, kpis, kv, page, raw, table
from ..stats import minimum_detectable_sharpe
from .point_in_time import DEFAULT_RULES, AvailabilityRule

VERDICTS = ("UTILISABLE", "UTILISABLE_AVEC_RESERVES", "NON_UTILISABLE", "SYNTHETIQUE")


def _expected_bars(ds: Dataset) -> int:
    a, b = ds.bars.index[0], ds.bars.index[-1]
    if ds.market.calendar == "all_days":
        return int((b - a) / pd.Timedelta(hours=float(getattr(ds.market, "bar_hours", 24.0)))) + 1
    return int(len(pd.bdate_range(a.tz_localize(None), b.tz_localize(None))))


def _stale_runs(close: pd.Series, min_len: int = 5) -> int:
    """Nombre de séquences d'au moins `min_len` clôtures strictement identiques (données figées ou marché fermé comblé)."""
    same = (close.diff() == 0).astype(int)
    runs, cur = 0, 0
    for v in same.to_numpy():
        cur = cur + 1 if v else 0
        if cur == min_len - 1:
            runs += 1
    return runs


def audit_dataset(ds: Dataset, manifest: dict | None = None, rule: AvailabilityRule | None = None, min_years: float = 5.0, universe_report: dict | None = None,
                  synthetic: bool | None = None, policy=None) -> dict:
    """Audit complet d'un jeu de données. `manifest` : manifeste d'importation (voir `ingest`) ; `universe_report` : `Universe.survivorship_report`."""
    from ..protocol import ProtocolPolicy

    policy = policy or ProtocolPolicy()
    synthetic = bool((manifest or {}).get("synthetic")) if synthetic is None else bool(synthetic)  # le manifeste fait foi
    bars, mk = ds.bars, ds.market
    n = int(len(bars))
    years = float((bars.index[-1] - bars.index[0]).days / 365.25)
    exp = _expected_bars(ds)
    lr = np.log(bars["close"]).diff().dropna()
    top = lr.abs().sort_values(ascending=False).head(5)
    rule = rule or DEFAULT_RULES.get(mk.name, DEFAULT_RULES["equity"])
    ppy = mk.periods_per_year

    blocking, reserves, notes = [], [], []
    errors = [i for i in ds.quality.issues if i.severity == "error"]
    for i in errors:
        blocking.append(f"anomalie bloquante : {i.code} ({i.count})" + (f" — {i.detail}" if i.detail else ""))
    if manifest is None and not synthetic:
        blocking.append("aucune provenance documentée (pas de manifeste d'importation) : des données non traçables ne peuvent pas servir à valider un modèle")
    if synthetic:
        notes.append("jeu de données SYNTHÉTIQUE : il ne prouve rien sur les marchés réels")
    if years < min_years:
        reserves.append(f"histoire courte : {years:.1f} an(s) < {min_years:.0f} an(s) recommandés")
    # Modèle commun : un marché n'a pas besoin, À LUI SEUL, d'une histoire assez longue pour être validé — c'est le panel qui apporte la puissance
    # statistique. Il lui faut seulement assez de barres pour produire des variables (échauffement de 100 barres) et quelques dizaines d'observations.
    from ..protocol import min_bars_for

    needed = min_bars_for(mk, policy)
    feasible = n >= needed
    if not feasible:
        blocking.append(f"{n} barres < {needed} minimum pour participer au modèle commun (échauffement des variables + observations)")
    elif n < 400:
        reserves.append(f"{n} barres : le marché participe au modèle commun mais y pèsera peu (moins de ~300 observations après l'échauffement)")
    if universe_report is None:
        reserves.append("univers non fourni : le biais de survie ne peut pas être évalué")
    elif universe_report.get("survivorship_risk") in ("ÉLEVÉ", "MOYEN"):
        reserves.append(f"risque de biais de survie {universe_report['survivorship_risk'].lower()}")
    adj_note = (manifest or {}).get("adjustment_note", "")
    parser_notes = (manifest or {}).get("parser", {}).get("notes", [])
    if any("RÉTROACTIF" in x or "rétroactif" in x for x in parser_notes + [adj_note]):
        reserves.append("prix ajustés rétroactivement : les rendements sont corrects, les niveaux de prix passés ne sont pas ceux connus à l'époque")
    reserves.append("coûts = hypothèses de démonstration (voir ci-dessous) : à calibrer sur le courtier ou la plateforme réellement visés")
    if any(i.severity == "warning" for i in ds.quality.issues):
        reserves.append("avertissements du contrôle qualité : " + ds.quality.summary())
    if "volume" not in bars or not (bars["volume"] > 0).mean() > 0.5:
        reserves.append("volume absent ou majoritairement nul : la capacité d'exécution ne peut pas être estimée")

    verdict = "SYNTHETIQUE" if synthetic else ("NON_UTILISABLE" if blocking else ("UTILISABLE_AVEC_RESERVES" if reserves else "UTILISABLE"))
    # puissance au mieux (observations indépendantes) d'un test final de la longueur prévue par le protocole
    mde_best = minimum_detectable_sharpe(policy.final_test_bars, ppy, policy.alpha, policy.power)
    return {
        "symbol": ds.symbol, "market": mk.name, "verdict": verdict, "synthetic": bool(synthetic), "package_version": __version__,
        "identification": {"data_hash": ds.data_hash, "start": str(bars.index[0]), "end": str(bars.index[-1]), "n_bars": n, "years": years, "periods_per_year": ppy},
        "provenance": ({"source": manifest["source"], "license_note": manifest["license_note"], "collected_at_utc": manifest["collected_at_utc"],
                        "format": manifest["format"], "raw_file": manifest["raw"]["original_name"], "raw_sha256": manifest["raw"]["sha256"],
                        "raw_rows": manifest["raw"]["n_rows"], "parser_notes": parser_notes, "adjustment_note": adj_note, "reproduce": manifest.get("reproduce")}
                       if manifest else None),
        "coverage": {"expected_bars_calendar": exp, "share_of_expected": float(n / max(exp, 1)),
                     "missing_values": {c: float(bars[c].isna().mean()) for c in bars.columns}, "zero_volume_share": float((bars["volume"] <= 0).mean()) if "volume" in bars else None,
                     "stale_runs_5plus": _stale_runs(bars["close"]), "columns": list(bars.columns)},
        "quality": ds.quality.to_dict(), "cleaning_actions": list(ds.cleaning),
        "extremes": [{"date": str(i.date()), "log_return": float(lr[i])} for i in top.index],
        "availability": {"rule": rule.description or "règle personnalisée", "session_close_utc": rule.session_close, "latency": rule.latency,
                         "note": "une barre n'est utilisée qu'à partir de cet instant (voir `as_of_dataset`)"},
        "costs": {"assumptions": mk.cost_assumptions(), "not_covered": list(NOT_COVERED)},
        "survivorship": universe_report,
        "sufficiency": {"bars_needed_by_protocol": int(needed), "bars_available": n, "protocol_feasible": bool(feasible),
                        "final_test_bars": policy.final_test_bars, "mde_sharpe_best_case": float(mde_best),
                        "reading": (f"pris isolément, un test final de {policy.final_test_bars} barres ne distinguerait pas du hasard un Sharpe annualisé inférieur à ≈ {mde_best:.2f}. "
                                    "Le modèle commun ne juge pas ce marché seul : il apprend sur tous les marchés de la classe d'actifs et sa validation porte sur l'ensemble "
                                    "(le nombre de marchés et de dates communes est évalué à l'entraînement).")},
        "blocking": blocking, "reserves": reserves, "notes": notes,
    }


def _section(a: dict) -> str:
    v = a["verdict"]
    kind = {"UTILISABLE": "ok", "UTILISABLE_AVEC_RESERVES": "warn", "NON_UTILISABLE": "bad", "SYNTHETIQUE": "info"}[v]
    label = {"UTILISABLE": "utilisable", "UTILISABLE_AVEC_RESERVES": "utilisable avec réserves", "NON_UTILISABLE": "NON utilisable", "SYNTHETIQUE": "synthétique : ne prouve rien sur les marchés réels"}[v]
    ident, cov, suf = a["identification"], a["coverage"], a["sufficiency"]
    h = [f"<h2>{esc(a['symbol'])} <span class='mute'>· marché {esc(a['market'])}</span></h2>", banner(f"<b>Verdict : {esc(label)}</b>", kind)]
    if a["blocking"]:
        h.append("<h3>Bloquant</h3><ul>" + "".join(f"<li>{esc(x)}</li>" for x in a["blocking"]) + "</ul>")
    if a["reserves"]:
        h.append("<h3>Réserves</h3><ul>" + "".join(f"<li>{esc(x)}</li>" for x in a["reserves"]) + "</ul>")
    if a["notes"]:
        h.append("".join(banner(esc(x), "info") for x in a["notes"]))
    h.append(kpis([("Barres", fmt(ident["n_bars"]), f"{ident['years']:.1f} an(s)"), ("Couverture du calendrier", f"{100 * cov['share_of_expected']:.1f} %", f"{cov['expected_bars_calendar']} attendues"),
                   ("Séquences figées (≥ 5)", fmt(cov["stale_runs_5plus"]), "clôtures identiques"), ("Sharpe détectable (au mieux)", fmt(suf["mde_sharpe_best_case"], 2), f"test final de {suf['final_test_bars']} barres")]))
    h.append("<h3>1. Provenance et reproductibilité</h3>")
    p = a["provenance"]
    if p:
        h.append(kv([("Source", p["source"]), ("Conditions d'utilisation", p["license_note"]), ("Collecté le (UTC)", p["collected_at_utc"]), ("Format", p["format"]),
                     ("Fichier brut", p["raw_file"]), ("SHA-256 du fichier brut", raw(f"<code>{esc(p['raw_sha256'])}</code>")), ("Lignes brutes", fmt(p["raw_rows"])),
                     ("Ajustements", p["adjustment_note"] or "—"), ("Reconstruction", raw(f"<code>{esc(p['reproduce'])}</code>"))]))
        h.append("<p class='mute'>Notes de l'analyseur :</p><ul>" + "".join(f"<li>{esc(x)}</li>" for x in p["parser_notes"]) + "</ul>")
    else:
        h.append(banner("Aucun manifeste : provenance non documentée.", "bad" if not a["synthetic"] else "info"))
    h.append(kv([("Empreinte du jeu de données", raw(f"<code>{esc(ident['data_hash'])}</code>")), ("Début", ident["start"]), ("Fin", ident["end"])]))
    h.append("<h3>2. Complétude et cohérence</h3>")
    q = a["quality"]
    h.append(table(["Anomalie", "Gravité", "Occurrences", "Détail"], [[i["code"], raw(badge(i["severity"], "bad" if i["severity"] == "error" else "warn")), i["count"], i.get("detail", "")] for i in q["issues"]]
                   ) if q["issues"] else "<p>Aucune anomalie signalée par le contrôle qualité.</p>")
    miss = {k: v for k, v in cov["missing_values"].items() if v > 0}
    h.append(kv([("Valeurs manquantes (après nettoyage)", ", ".join(f"{k} : {100 * v:.2f} %" for k, v in miss.items()) or "aucune"),
                 ("Barres à volume nul", pct_(cov["zero_volume_share"])), ("Actions de nettoyage", "; ".join(a["cleaning_actions"]) or "aucune")]))
    h.append("<p class='mute'>Cinq plus grands mouvements journaliers (à vérifier à la main : vrai événement ou erreur ?)</p>")
    h.append(table(["Date", "Rendement logarithmique"], [[e["date"], fmt(e["log_return"], 4)] for e in a["extremes"]]))
    h.append("<h3>3. Disponibilité : que savait-on, et quand ?</h3>")
    av = a["availability"]
    h.append(kv([("Règle de disponibilité", av["rule"]), ("Clôture (UTC)", av["session_close_utc"] or "fin de la barre de 24 h"), ("Latence de publication", av["latency"]), ("Remarque", av["note"])]))
    h.append("<h3>4. Biais de survie</h3>")
    s = a["survivorship"]
    h.append(kv([("Risque", s["survivorship_risk"]), ("Membres / avec données", f"{s['n_members']} / {s['n_with_data']}"), ("Sorties enregistrées", ", ".join(s["removed"]) or "aucune"),
                 ("Séries arrêtées sans sortie", ", ".join(x["symbol"] for x in s["series_stopped_without_recorded_exit"]) or "aucune")]) + "".join(f"<p class='mute'>{esc(x)}</p>" for x in s["notes"])
             if s else "<p>Univers non fourni : biais de survie non évaluable.</p>")
    h.append("<h3>5. Coûts supposés et limites</h3>")
    h.append(kv([(k, fmt(v, 2)) for k, v in a["costs"]["assumptions"].items()]))
    h.append("<p class='mute'>Non modélisé :</p><ul>" + "".join(f"<li>{esc(x)}</li>" for x in a["costs"]["not_covered"]) + "</ul>")
    h.append("<h3>6. Ce marché peut-il participer au modèle commun ?</h3>")
    h.append(kv([("Barres minimales pour participer au modèle commun", fmt(suf["bars_needed_by_protocol"])), ("Barres disponibles", fmt(suf["bars_available"])),
                 ("Participation possible", "oui" if suf["protocol_feasible"] else "NON")]) + f"<p>{esc(suf['reading'])}</p>")
    return "".join(h)


def pct_(x) -> str:
    return "—" if x is None else f"{100 * float(x):.2f} %"


def write_data_audit(out_dir, audits: list[dict], title: str = "Audit des données") -> tuple[pathlib.Path, pathlib.Path]:
    """Écrit `data_audit.html` (lecture) et `data_audit.json` (machine) : un rapport par jeu de données."""
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = table(["Jeu de données", "Marché", "Barres", "Années", "Verdict", "Bloquants", "Réserves"],
                    [[a["symbol"], a["market"], a["identification"]["n_bars"], fmt(a["identification"]["years"], 1), a["verdict"], len(a["blocking"]), len(a["reserves"])] for a in audits])
    body = ("<p>Un rapport par jeu de données, produit avant toute étude. <b>Ce rapport ne dit pas si un modèle gagne : il dit si les données permettent d'en juger.</b></p>"
            + summary + "".join(_section(a) for a in audits))
    html_path, json_path = out / "data_audit.html", out / "data_audit.json"
    html_path.write_text(page(title, body, "provenance · qualité · disponibilité · biais · coûts · suffisance", __version__), encoding="utf-8")
    json_path.write_text(json.dumps(audits, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return html_path, json_path
