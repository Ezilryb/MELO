"""Rendu HTML commun aux rapports 0.3.0 : pages autonomes (aucune ressource externe), SVG intégrés, mêmes couleurs que `reporting.py`.

Principe éditorial : un rapport dit d'abord CE QUI EST ÉTABLI et CE QUI NE L'EST PAS ; il ne résume jamais un résultat par un
simple « vert/rouge » sans montrer l'incertitude, les coûts, les références et les limites.
"""
from __future__ import annotations

import html
import math
from datetime import datetime, timezone

import numpy as np

BASE_CSS = """
:root{color-scheme:light dark;--fg:#1f2328;--bg:#ffffff;--mute:#59636e;--line:#d1d9e0;--card:#f6f8fa;--ok:#1a7f37;--ko:#9a6700;--bad:#cf222e;--acc:#0969da}
@media (prefers-color-scheme:dark){:root{--fg:#e6edf3;--bg:#0d1117;--mute:#9198a1;--line:#30363d;--card:#161b22;--ok:#3fb950;--ko:#d29922;--bad:#f85149;--acc:#58a6ff}}
body{font:15px/1.55 -apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;color:var(--fg);background:var(--bg);margin:0}
main{max-width:1120px;margin:0 auto;padding:24px 20px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:38px 0 8px;padding-top:14px;border-top:1px solid var(--line)}
h3{font-size:15px;margin:22px 0 6px}p,li{max-width:900px}.mute{color:var(--mute);font-size:13px}
.banner{background:var(--card);border:1px solid var(--ko);border-left:5px solid var(--ko);padding:10px 14px;border-radius:6px;margin:16px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:14px 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}.kpi b{display:block;font-size:24px}
.wrap{overflow-x:auto}table.t{border-collapse:collapse;font-size:13px;width:100%}
table.t th,table.t td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:right;white-space:nowrap}
table.t th{background:var(--card);position:sticky;top:0}table.t td:first-child,table.t th:first-child,table.t td:nth-child(2),table.t th:nth-child(2){text-align:left}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:600;border:1px solid}
.b-ok{color:var(--ok);border-color:var(--ok)}.b-ko{color:var(--mute);border-color:var(--line)}
.c-ok{color:var(--ok);font-weight:700;text-align:center!important}.c-ko{color:var(--bad);text-align:center!important}
img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:6px}code{background:var(--card);padding:1px 5px;border-radius:4px}
"""

EXTRA_CSS = """
.b-bad{color:var(--bad);border-color:var(--bad)}.b-warn{color:var(--ko);border-color:var(--ko)}.b-info{color:var(--acc);border-color:var(--acc)}
.crit{display:grid;grid-template-columns:24px 1fr;gap:2px 10px;margin:6px 0;padding:8px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card)}
.crit .ico{font-weight:700}.crit.ok .ico{color:var(--ok)}.crit.ko .ico{color:var(--bad)}
.kv td{padding:3px 10px 3px 0;vertical-align:top;font-size:14px}.kv td:first-child{color:var(--mute);white-space:nowrap}
.status{display:inline-block;font-size:18px;font-weight:700;padding:4px 14px;border-radius:8px;border:2px solid}
.s-PROMOTE{color:var(--ok);border-color:var(--ok)}.s-KEEP_CHAMPION{color:var(--acc);border-color:var(--acc)}
.s-NO_CHAMPION{color:var(--ko);border-color:var(--ko)}.s-INSUFFICIENT_EVIDENCE{color:var(--mute);border-color:var(--mute)}
svg text{fill:var(--fg);font:11px sans-serif}svg .ax{stroke:var(--line)}svg .mute{fill:var(--mute)}
"""
STATUS_TEXT = {
    "PROMOTE": "Promotion : tous les critères préétablis sont satisfaits",
    "KEEP_CHAMPION": "Champion conservé",
    "NO_CHAMPION": "Aucun champion : aucun avantage démontré (test de puissance suffisante)",
    "INSUFFICIENT_EVIDENCE": "Preuves insuffisantes : absence de preuve, pas preuve d'absence",
}


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def fmt(x, d: int = 3) -> str:
    if x is None:
        return "—"
    if isinstance(x, (bool, np.bool_)):
        return "oui" if x else "non"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}".replace(",", " ")
    try:
        v = float(x)
    except (TypeError, ValueError):
        return esc(x)
    if not math.isfinite(v):
        return "—"
    return f"{v:.{d}f}"


def pct(x, d: int = 1) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    return "—" if not math.isfinite(v) else f"{100 * v:.{d}f} %"


def badge(text: str, kind: str = "ko") -> str:
    return f'<span class="badge b-{kind}">{esc(text)}</span>'


def table(header: list[str], rows: list[list], cls: str = "t") -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c if isinstance(c, _Raw) else esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="wrap"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


class _Raw(str):
    """Fragment HTML déjà construit (non échappé)."""


def raw(s: str) -> _Raw:
    return _Raw(s)


def kv(pairs: list[tuple]) -> str:
    return '<table class="kv">' + "".join(f"<tr><td>{esc(k)}</td><td>{v if isinstance(v, _Raw) else esc(v)}</td></tr>" for k, v in pairs) + "</table>"


def kpis(items: list[tuple[str, str, str]]) -> str:
    return '<div class="kpis">' + "".join(f'<div class="kpi"><span class="mute">{esc(a)}</span><b>{esc(b)}</b><span class="mute">{esc(c)}</span></div>' for a, b, c in items) + "</div>"


def banner(text: str, kind: str = "warn") -> str:
    color = {"warn": "var(--ko)", "bad": "var(--bad)", "ok": "var(--ok)", "info": "var(--acc)"}[kind]
    return f'<div class="banner" style="border-color:{color};border-left-color:{color}">{text}</div>'


def criterion(c: dict) -> str:
    ok = c["passed"]
    v = c.get("value")
    if isinstance(v, dict):
        v = " · ".join(f"{k} = {fmt(x)}" for k, x in v.items() if not isinstance(x, (list, dict)))
    th = c.get("threshold")
    if isinstance(th, dict):
        th = " · ".join(f"{k} = {fmt(x) if not isinstance(x, list) else x}" for k, x in th.items())
    return (f'<div class="crit {"ok" if ok else "ko"}"><span class="ico">{"✓" if ok else "✗"}</span><div><b>{esc(c["label"])}</b><br>'
            f'<span class="mute">mesuré : {esc(v)} — seuil : {esc(th)}{(" — " + esc(c["detail"])) if c.get("detail") else ""}</span></div></div>')


def page(title: str, body: str, subtitle: str = "", version: str = "") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return (f'<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{esc(title)}</title><style>{BASE_CSS}{EXTRA_CSS}</style></head><body><main>"
            f'<h1>{esc(title)}</h1><p class="mute">{esc(subtitle)}{" · " if subtitle else ""}MMLab {esc(version)} · généré le {stamp}</p>{body}</main></body></html>')


# ---------------------------------------------------------------------------
# Graphiques SVG
# ---------------------------------------------------------------------------
def svg_lines(series: dict[str, list[float]], width: int = 640, height: int = 220, title: str = "", log: bool = False) -> str:
    """Courbes superposées (valeurs déjà alignées). Rien d'autre qu'un repère : pas de promesse de lecture au-delà des données."""
    arrs = {k: np.asarray(v, dtype=float) for k, v in series.items() if len(v)}
    if not arrs:
        return ""
    allv = np.concatenate([a[np.isfinite(a)] for a in arrs.values()])
    lo, hi = float(allv.min()), float(allv.max())
    if hi - lo < 1e-12:
        hi = lo + 1.0
    pad, w, h = 38, width, height
    colors = ["#0969da", "#cf222e", "#1a7f37", "#9a6700", "#8250df", "#57606a"]
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px" role="img" aria-label="{esc(title)}">']
    out.append(f'<text x="{pad}" y="14">{esc(title)}</text>')
    for i in range(5):
        y = pad / 2 + 14 + (h - pad - 14) * i / 4
        val = hi - (hi - lo) * i / 4
        out.append(f'<line class="ax" x1="{pad}" x2="{w - 8}" y1="{y:.1f}" y2="{y:.1f}"/><text class="mute" x="2" y="{y + 4:.1f}">{val:.2f}</text>')
    for j, (name, a) in enumerate(arrs.items()):
        n = len(a)
        step = max(1, n // 400)
        pts = " ".join(f"{pad + (w - pad - 8) * k / max(n - 1, 1):.1f},{pad / 2 + 14 + (h - pad - 14) * (1 - (a[k] - lo) / (hi - lo)):.1f}" for k in range(0, n, step) if np.isfinite(a[k]))
        out.append(f'<polyline fill="none" stroke="{colors[j % len(colors)]}" stroke-width="1.6" points="{pts}"/>')
        out.append(f'<text x="{pad + 6 + 120 * j}" y="{h - 6}" fill="{colors[j % len(colors)]}" style="fill:{colors[j % len(colors)]}">{esc(name)}</text>')
    out.append("</svg>")
    return "".join(out)


def svg_reliability(table_: list[dict], width: int = 360, height: int = 300, title: str = "Courbe de fiabilité") -> str:
    """Fréquence observée contre probabilité annoncée, avec intervalle de Wilson et effectif de chaque tranche (tranches peu fournies : creuses)."""
    if not table_:
        return ""
    pm = np.array([t["p_mean"] for t in table_])
    fr = np.array([t["freq_up"] for t in table_])
    lo, hi = float(min(pm.min(), fr.min(), 0.35) - 0.02), float(max(pm.max(), fr.max(), 0.65) + 0.02)
    pad = 40
    sx = lambda v: pad + (width - pad - 12) * (v - lo) / (hi - lo)  # noqa: E731
    sy = lambda v: height - pad - (height - pad - 20) * (v - lo) / (hi - lo)  # noqa: E731
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px" role="img" aria-label="{esc(title)}">',
           f'<text x="{pad}" y="14">{esc(title)}</text>', f'<line class="ax" x1="{sx(lo):.1f}" y1="{sy(lo):.1f}" x2="{sx(hi):.1f}" y2="{sy(hi):.1f}" stroke-dasharray="4 3"/>']
    for t in table_:
        x = sx(t["p_mean"])
        col = "#0969da" if t["reliable"] else "#9198a1"
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{sy(t["ci_low"]):.1f}" y2="{sy(t["ci_high"]):.1f}" stroke="{col}" stroke-width="1.2"/>')
        out.append(f'<circle cx="{x:.1f}" cy="{sy(t["freq_up"]):.1f}" r="{3.4 if t["reliable"] else 2.4}" fill="{col if t["reliable"] else "none"}" stroke="{col}"/>')
    out.append(f'<text class="mute" x="{pad}" y="{height - 8}">probabilité annoncée →</text><text class="mute" x="2" y="{height / 2:.0f}" transform="rotate(-90 8 {height / 2:.0f})">fréquence observée</text>')
    out.append("</svg>")
    return "".join(out)


def svg_bars(labels: list[str], values: list[float], width: int = 640, height: int = 200, title: str = "", fmt_: str = "{:.2f}", ci: list | None = None) -> str:
    """Barres horizontales avec valeur ; `ci` : liste de (bas, haut) facultative (intervalle exact)."""
    n = len(values)
    if not n:
        return ""
    vmax = max(max(values), max((c[1] for c in ci), default=0.0), 1e-9) if ci else max(max(values), 1e-9)
    row = (height - 24) / n
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px" role="img" aria-label="{esc(title)}"><text x="4" y="12">{esc(title)}</text>']
    for i, (lab, v) in enumerate(zip(labels, values)):
        y = 22 + i * row
        bw = (width - 260) * v / vmax
        out.append(f'<text x="4" y="{y + row * 0.62:.1f}">{esc(lab)}</text><rect x="200" y="{y + 2:.1f}" width="{max(bw, 1):.1f}" height="{row - 6:.1f}" fill="#0969da" opacity=".75"/>')
        if ci:
            a, b = ci[i]
            xa, xb = 200 + (width - 260) * a / vmax, 200 + (width - 260) * b / vmax
            yy = y + row / 2 - 1
            out.append(f'<line x1="{xa:.1f}" x2="{xb:.1f}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="#cf222e" stroke-width="2"/>')
        out.append(f'<text class="mute" x="{206 + bw:.1f}" y="{y + row * 0.62:.1f}">{fmt_.format(v)}</text>')
    out.append("</svg>")
    return "".join(out)
