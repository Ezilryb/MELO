"""Extraction des données des rapports du modèle.

Le logiciel n'affiche jamais les pages HTML : il « pompe » leurs données et redessine lui-même les graphiques. Quand le JSON du rapport
contient déjà les chiffres, on les lit directement ; les deux courbes qui n'existent que dans le SVG (capital cumulé, fiabilité) sont
reconstruites à partir de la géométrie du SVG. Aucune donnée n'est modifiée ni complétée.

Format d'un graphique : {"id", "title", "kind": "line" | "bars" | "reliability", ...} (voir les fonctions ci-dessous).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

NUM = r"-?\d+(?:\.\d+)?"


def _attrs(tag: str) -> dict:
    return dict(re.findall(r'([\w:-]+)="([^"]*)"', tag))


def _unesc(s: str) -> str:
    return s.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&#x27;", "'")


# ---------------------------------------------------------------------------------------------------------------------
# SVG
# ---------------------------------------------------------------------------------------------------------------------
def _line_chart(svg: str, title: str) -> dict | None:
    ticks = []  # (y_pixel, valeur) : un graduation = trait d'axe + texte « mute » placé 4 px plus bas, à x=2
    for m in re.finditer(r'<text class="mute" x="2" y="(' + NUM + r')">(' + NUM + r")</text>", svg):
        ticks.append((float(m.group(1)) - 4.0, float(m.group(2))))
    if len(ticks) < 2 or ticks[0][0] == ticks[-1][0]:
        return None
    (y0, v0), (y1, v1) = ticks[0], ticks[-1]
    slope = (v1 - v0) / (y1 - y0)
    legend = {}
    for m in re.finditer(r'<text x="[^"]*" y="[^"]*" fill="([^"]+)"[^>]*>([^<]*)</text>', svg):
        legend[m.group(1)] = _unesc(m.group(2))
    series = []
    for m in re.finditer(r"<polyline[^>]*>", svg):
        a = _attrs(m.group(0))
        pts = [tuple(map(float, p.split(","))) for p in a.get("points", "").split() if "," in p]
        if not pts:
            continue
        color = a.get("stroke", "#0969da")
        series.append({"name": legend.get(color, f"série {len(series) + 1}"), "color": color, "values": [v0 + (py - y0) * slope for _, py in pts]})
    return {"id": "svg-line", "title": title, "kind": "line", "series": series, "y_fmt": "{:.2f}"} if series else None


def _reliability_chart(svg: str, title: str) -> dict | None:
    diag = re.search(r'<line class="ax" x1="(' + NUM + r')" y1="(' + NUM + r')" x2="(' + NUM + r')" y2="(' + NUM + r')" stroke-dasharray', svg)
    if not diag:
        return None
    x1, y1, x2, y2 = (float(diag.group(i)) for i in range(1, 5))
    if x2 == x1 or y1 == y2:
        return None
    nx = lambda px: (px - x1) / (x2 - x1)  # noqa: E731  (la diagonale est y = x : elle sert d'échelle commune)
    ny = lambda py: (y1 - py) / (y1 - y2)  # noqa: E731
    whisk = {}
    for m in re.finditer(r'<line x1="(' + NUM + r')" x2="' + NUM + r'" y1="(' + NUM + r')" y2="(' + NUM + r')" stroke="', svg):
        whisk[round(float(m.group(1)), 1)] = (ny(float(m.group(2))), ny(float(m.group(3))))
    pts = []
    for m in re.finditer(r"<circle[^>]*>", svg):
        a = _attrs(m.group(0))
        cx, cy = float(a["cx"]), float(a["cy"])
        lo_hi = whisk.get(round(cx, 1))
        lo, hi = (min(lo_hi), max(lo_hi)) if lo_hi else (ny(cy), ny(cy))
        pts.append({"x": nx(cx), "y": ny(cy), "lo": lo, "hi": hi, "reliable": float(a.get("r", 3)) > 3.0})
    return {"id": "svg-reliability", "title": title, "kind": "reliability", "points": pts,
            "note": "Probabilité annoncée (horizontal) contre fréquence observée (vertical) ; la diagonale est la calibration parfaite. Cercles pleins : tranches assez fournies."} if pts else None


def svg_charts(html: str) -> list[dict]:
    out = []
    for m in re.finditer(r"<svg[^>]*>.*?</svg>", html, flags=re.S):
        svg = m.group(0)
        title = _unesc(_attrs(re.match(r"<svg[^>]*>", svg).group(0)).get("aria-label", "graphique"))
        ch = _reliability_chart(svg, title) if "fiabilité" in title.lower() or "stroke-dasharray" in svg else _line_chart(svg, title)
        if ch:
            ch["id"] = f"{ch['kind']}-{len(out) + 1}"
            out.append(ch)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------------------------------------------------
def _final(v: dict) -> dict:
    f = v.get("final")
    return f if isinstance(f, dict) else {}


def charts_from_validation(v: dict) -> list[dict]:
    f, out = _final(v), []
    m = f.get("metrics") or {}
    labels, vals = [], []
    for k, lab in (("base", "Coûts de base"), ("adverse", "Coûts défavorables"), ("stress", "Coûts de stress")):
        x = (m.get(k) or {}).get("sharpe")
        if x is not None:
            labels.append(lab)
            vals.append(float(x))
    if vals:
        out.append({"id": "sharpe-costs", "title": "Sharpe net du test final selon les coûts", "kind": "bars", "labels": labels, "values": vals, "fmt": "{:.2f}", "baseline": 0.0})
    blocks = ((m.get("base") or {}).get("subperiods") or {}).get("block_sharpes")
    if blocks:
        out.append({"id": "sharpe-blocks", "title": "Sharpe par sous-période du test final", "kind": "bars", "labels": [f"Bloc {i + 1}" for i in range(len(blocks))],
                    "values": [float(b) for b in blocks], "fmt": "{:.2f}", "baseline": 0.0})
    return out


def charts_from_training(t: dict) -> list[dict]:
    dev = t.get("development") or {}
    out = []
    chosen = (dev.get("selection") or {}).get("chosen")
    fi = dev.get("feature_importance") or {}
    kind = chosen if chosen in fi else next(iter(fi), None)
    if kind:
        feats = sorted(fi[kind].get("features", []), key=lambda r: abs(r.get("mean", 0.0)), reverse=True)[:8]
        if feats:
            out.append({"id": "feat-importance", "title": f"Variables les plus utiles ({kind})", "kind": "bars", "labels": [f["feature"] for f in feats],
                        "values": [float(f["mean"]) for f in feats], "fmt": "{:.3f}", "baseline": 0.0})
    w = (dev.get("ensemble_weights") or {}).get("final")
    if w:
        out.append({"id": "ens-weights", "title": "Poids des modèles dans l'ensemble", "kind": "bars", "labels": list(w), "values": [float(x) for x in w.values()], "fmt": "{:.2f}", "baseline": 0.0})
    cands = dev.get("candidates") or {}
    aucs = {k: c.get("auc") for k, c in cands.items() if c.get("auc") is not None}
    if aucs:
        out.append({"id": "cand-auc", "title": "AUC des candidats (hors pli, 0,5 = hasard)", "kind": "bars", "labels": list(aucs), "values": [float(x) for x in aucs.values()],
                    "fmt": "{:.3f}", "baseline": 0.5})
    return out


def _read_json(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def study_charts(study_dir: str | Path | None) -> list[dict]:
    """Tous les graphiques de la dernière étude d'un symbole (validation puis apprentissage). Silencieux si les fichiers manquent."""
    if not study_dir:
        return []
    d, out = Path(study_dir), []
    try:
        html = (d / "validation_report.html").read_text(encoding="utf-8")
        out += svg_charts(html)
    except OSError:
        pass
    out += charts_from_validation(_read_json(d / "validation_summary.json"))
    out += charts_from_training(_read_json(d / "training_report.json"))
    seen, uniq = set(), []
    for c in out:  # numérotation unique
        c["id"] = f"{c['id']}#{len(uniq)}"
        if c["id"] not in seen:
            seen.add(c["id"])
            uniq.append(c)
    return uniq


def market_charts(pred: dict) -> list[dict]:
    """Les trois graphiques d'une requête (comme le prototype) : prix en bougies, volume relatif, confiance du modèle."""
    out = []
    bars = pred.get("bars30") or []
    sym = pred.get("symbol", "")
    if bars:
        out.append({"id": "candles", "title": f"Prix ({len(bars)} dernières bougies)", "kind": "candles", "candles": [[b[1], b[2], b[3], b[4]] for b in bars]})
        vols = [b[5] for b in bars]
        mean = sum(vols) / len(vols) if vols else 0.0
        if mean > 0:
            out.append({"id": "volume", "title": "Volume relatif", "kind": "line", "axes": False, "series": [{"name": "volume", "values": [v / mean for v in vols]}]})
    elif pred.get("closes"):
        closes = pred["closes"]
        out.append({"id": "closes", "title": f"Clôtures récentes ({len(closes)} jours)", "kind": "line", "axes": False, "series": [{"name": sym or "prix", "values": [float(c[1]) for c in closes]}]})
    ps = pred.get("p_series") or []
    if ps:
        out.append({"id": "p-up", "title": "Confiance du modèle (probabilité de hausse calibrée)", "kind": "line", "axes": False, "series": [{"name": "p(hausse)", "values": [float(p[1]) for p in ps]}]})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Statistiques du modèle (page Entraînement)
# ---------------------------------------------------------------------------------------------------------------------
def _fr(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def compact_stats(study_dir: str | Path | None) -> dict:
    """Chiffres propres au modèle : statut, critères du test final, discrimination, calibration, Sharpe net, Sharpe déflaté, puissance."""
    if not study_dir:
        return {}
    d = Path(study_dir)
    v, t = _read_json(d / "validation_summary.json"), _read_json(d / "training_report.json")
    if not v and not t:
        return {}
    f, crit = _final(v), v.get("criteria") or []
    tiles: list[dict] = []

    def tile(label, value, level, hint=""):
        tiles.append({"label": label, "value": value, "level": level, "hint": hint})

    disc = f.get("discrimination") or {}
    if disc:
        lo = disc.get("ci_low")
        tile("AUC (test final)", f"{_fr(disc['auc'])} · IC 95 % {_fr(lo)}–{_fr(disc['ci_high'])}", "good" if lo is not None and lo > 0.5 else "warn",
             "0,5 = hasard. Bon signe seulement si l'intervalle exclut 0,5.")
    cal = f.get("calibration") or {}
    if cal:
        tile("Gain de Brier vs référence", _fr(cal["brier_skill"]), "good" if cal["brier_skill"] > 0 else "bad", "Positif = meilleur que prédire toujours la fréquence moyenne.")
        tile("Erreur de calibration (ECE)", _fr(cal["ece"]), "good" if cal["ece"] <= 0.08 else "warn", "Plus c'est bas, plus les probabilités annoncées sont fiables.")
    sh = f.get("sharpe") or {}
    if sh:
        tile("Sharpe net annualisé", f"{_fr(sh['sharpe'], 2)} · IC 95 % {_fr(sh['ci_low'], 2)}–{_fr(sh['ci_high'], 2)}", "good" if sh["ci_low"] > 0 else "warn",
             "Après coûts, sur la période de test final seulement.")
    dsr = (f.get("dsr") or {}).get("dsr")
    if dsr is not None:
        tile("Sharpe déflaté (DSR)", _fr(dsr, 2), "good" if dsr >= 0.95 else "warn", "Corrige le Sharpe du nombre d'essais. Seuil du protocole : 0,95.")
    pw = f.get("power") or {}
    if pw:
        tile("Plus petit Sharpe détectable", _fr(pw["mde_sharpe_annual"], 2), "good" if pw.get("adequate") else "warn", "Un test peu puissant ne peut pas conclure à l'absence d'avantage.")
    dev = t.get("development") or {}
    pbo = (dev.get("pbo") or {}).get("pbo")
    if pbo is not None:
        tile("Probabilité de surajustement (PBO)", _fr(pbo, 2), "good" if pbo < 0.5 else "warn", "Plus c'est bas, mieux c'est.")
    chosen = (dev.get("selection") or {}).get("chosen")
    return {
        "status": v.get("status"), "explanation": v.get("explanation", ""), "final_test_opened": bool(v.get("final_test_opened")),
        "criteria_total": len(crit), "criteria_passed": sum(1 for c in crit if c.get("passed")),
        "failed": [c.get("label", c.get("id")) for c in crit if not c.get("passed")],
        "n_test": (crit[0].get("value") or {}).get("n_test") if crit else None, "window": f.get("window"), "chosen_model": chosen,
        "seconds": dev.get("seconds"), "trials": dev.get("trials_logged"), "tiles": tiles,
    }
