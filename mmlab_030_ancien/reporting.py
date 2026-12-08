"""Rapport HTML autonome (graphiques intégrés en base64) destiné à la présentation des résultats."""
from __future__ import annotations

import base64
import html
import io

import numpy as np
import pandas as pd

from .data import CONTROL_SYMBOLS
from .pipeline import CRITERIA

try:  # les graphiques sont facultatifs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

SHORT = {"Passif · poids égaux": "passif · égal", "Passif · inverse de la volatilité": "passif · inv. vol.",
         "Passif · variance minimale (Ledoit-Wolf)": "passif · var. min.", "Tendance 60 j · inverse de la volatilité": "tendance · inv. vol."}

CSS = """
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


def _f(x, d=2) -> str:
    return "—" if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)) else f"{x:.{d}f}"


def _pct(x, d=1) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f} %"


def _table(df: pd.DataFrame) -> str:
    return f'<div class="wrap">{df.to_html(index=False, border=0, classes="t", escape=False)}</div>'


def _img(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f'<img alt="graphique" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"/>'


def _label(sym: str) -> str:
    return sym + (" (contrôle +)" if sym in CONTROL_SYMBOLS else "")


def _fig_curves(R) -> str:
    if plt is None:
        return ""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, r in zip(axes.ravel(), R["results"]):
        ax.plot(((1 + r.refs["passif"]["net"]).cumprod() - 1) * 100, color="#8c959f", lw=1.6, label="passif")
        for o in r.outcomes:
            ax.plot(((1 + o.net_hold).cumprod() - 1) * 100, lw=1.1, label=o.model)
        ax.set_title(_label(r.dataset.symbol), fontsize=10)
        ax.axhline(0, color="k", lw=0.5)
    ax = axes.ravel()[-1]
    for label, curve in R["portfolio_curves"].items():
        ax.plot(curve * 100, lw=1.2, label=SHORT.get(label, label))
    ax.set_title("Portefeuilles multi-marchés", fontsize=10)
    ax.axhline(0, color="k", lw=0.5)
    for a in axes.ravel():
        a.tick_params(labelsize=8)
        a.xaxis.set_major_locator(mdates.YearLocator(1))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0, 0].legend(fontsize=7)
    ax.legend(fontsize=7)
    fig.suptitle("Rendement cumulé net de coûts sur le test final (%)", fontsize=11)
    fig.tight_layout()
    return _img(fig)


def _fig_forest(R) -> str:
    if plt is None:
        return ""
    t = R["table"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(t) + 1.2))
    for i, row in t.iterrows():
        ok = row["verdict"] == "AVANTAGE DÉMONTRÉ"
        ax.errorbar(row["sharpe_net"], i, xerr=[[row["sharpe_net"] - row["ic_bas"]], [row["ic_haut"] - row["sharpe_net"]]],
                    fmt="o", color="#1a7f37" if ok else "#6e7781", capsize=3, ms=4)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{_label(s)} · {m}" for s, m in zip(t["symbole"], t["modèle"])], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Sharpe net annualisé, test final — intervalle de confiance à 95 %\n(vert : avantage démontré)")
    fig.tight_layout()
    return _img(fig)


def render_report(R: dict, path) -> None:
    cfg, table, meta, hl = R["config"], R["table"], R["meta"], R["headline"]
    esc = html.escape
    ledger_ok, tamper = R["paper"]["ledger_ok"], R["paper"]["tamper"]["detected"]
    leaks = sum(len(v) for v in R["audits"].values())
    parts = [f"<h1>Moteur de recherche quantitatif multi-marchés — rapport de démonstration</h1>",
             f'<p class="mute">Version {esc(meta["version"])} · code {esc(meta["code_version"])} · généré le {esc(meta["generated_at"])} · '
             f'Python {meta["python"]}, pandas {meta["pandas"]}, scikit-learn {meta["sklearn"]}</p>',
             '<div class="banner"><b>Données synthétiques.</b> Ce rapport valide la <b>mécanique</b> du système (contrôles négatifs et '
             "positif). Il ne dit rien de la rentabilité d'une stratégie sur de vrais marchés. Aucun ordre réel n'est exécuté.</div>"]

    # 1. Synthèse ------------------------------------------------------------
    parts += ["<h2>1. Synthèse</h2>", '<div class="kpis">',
              f'<div class="kpi"><b>{hl["neg_false_positive"]} / {hl["neg_total"]}</b>faux positifs sur les contrôles négatifs (marchés sans avantage)</div>',
              f'<div class="kpi"><b>{hl["pos_detected"]} / {hl["pos_total"]}</b>stratégies déclarées gagnantes sur le contrôle positif (tendance injectée)</div>',
              f'<div class="kpi"><b>{R["n_trials"]}</b>essais pré-enregistrés (base du Sharpe déflaté)</div>',
              f'<div class="kpi"><b>{leaks}</b>variable(s) non causale(s) détectée(s) par l\'audit anti-fuite</div>',
              f'<div class="kpi"><b>{"intacte" if ledger_ok else "ALTÉRÉE"}</b>chaîne du registre de signaux · altération simulée détectée : {"oui" if tamper else "non"}</div>',
              "</div>"]
    pos = table[table["symbole"].isin(CONTROL_SYMBOLS)]
    won = ", ".join(pos[pos["verdict"] == "AVANTAGE DÉMONTRÉ"]["modèle"]) or "aucune"
    parts.append(f"<p>Sur le contrôle positif, les stratégies déclarées gagnantes sont : <b>{esc(won)}</b>. Les autres échouent à au moins un critère "
                 "(par exemple la correction du nombre d'essais, ou parce qu'une stratégie de retour à la moyenne ne peut pas exploiter une tendance). "
                 "Le seuil d'acceptation est volontairement exigeant : un avantage faible, même réel, ne sera pas déclaré sur un échantillon court.</p>"
                 "<p><b>Ce rapport est un tirage unique</b> : il ne mesure ni le taux de faux positifs ni la puissance du protocole, et un tirage peut être plus ou moins "
                 "favorable que la moyenne. Cette mesure se fait par simulation de Monte-Carlo sur de nombreux univers : "
                 "<code>python examples/calibration_montecarlo.py</code> (résultats dans <code>calibration_montecarlo.json</code> et dans la note de cadrage).</p>")

    # 2. Données ---------------------------------------------------------------
    rows = []
    for sym, d in R["datasets"].items():
        q = d.quality
        rows.append({"jeu de données": _label(sym), "marché": d.market.label, "barres": q.n_rows, "début": q.start, "fin": q.end,
                     "nettoyage": esc("; ".join(d.cleaning) or "aucune action"), "problèmes détectés": esc(q.summary()),
                     "audit anti-fuite": "aucune fuite" if not R["audits"][sym] else esc(", ".join(R["audits"][sym])),
                     "empreinte": f"<code>{d.data_hash[:8]}</code>"})
    parts += ["<h2>2. Qualité des données et audit anti-fuite</h2>", _table(pd.DataFrame(rows)),
              '<p class="mute">Les « rendements extrêmes » signalés sur la crypto sont des queues épaisses simulées (avertissement, non bloquant). '
              "L'audit anti-fuite recalcule chaque variable sur des séries tronquées : une variable causale ne change jamais.</p>"]

    # 3. Coûts -------------------------------------------------------------------
    rows = [{"marché": d.market.label, "hypothèse": k, "valeur": v}
            for sym, d in R["datasets"].items() if sym not in CONTROL_SYMBOLS for k, v in d.market.cost_assumptions().items()]
    parts += ["<h2>3. Hypothèses de coûts par marché</h2>", _table(pd.DataFrame(rows)),
              '<p class="mute">Valeurs de démonstration à calibrer sur le courtier ou la plateforme réellement utilisés. Le stress de coûts (×2, ×3) '
              "est appliqué à chaque stratégie.</p>"]

    # 4. Résultats ---------------------------------------------------------------
    t = table.copy()
    shown = pd.DataFrame({
        "jeu de données": t["symbole"].map(_label), "modèle": t["modèle"],
        "Sharpe net [IC 95 %]": [f"{_f(a)} [{_f(b)} ; {_f(c)}]" for a, b, c in zip(t["sharpe_net"], t["ic_bas"], t["ic_haut"])],
        "rend. ann.": t["rend_ann"].map(_pct), "vol.": t["vol_ann"].map(_pct), "perte max.": t["max_dd"].map(_pct),
        "rotation/an": t["rotation"].map(lambda x: _f(x, 1)), "trans.": t["n_trans"],
        "espérance nette/trans.": t["esp_nette_trans"].map(lambda x: _pct(x, 2)), "coûts/an": t["cout_ann"].map(_pct),
        "p ajustée": t["p_ajustee"].map(lambda x: _f(x, 3)), "Sharpe déflaté": t["dsr"].map(lambda x: _f(x, 3)),
        "verdict": [f'<span class="badge {"b-ok" if v == "AVANTAGE DÉMONTRÉ" else "b-ko"}">{v.lower()}</span>' for v in t["verdict"]],
    })
    parts += ["<h2>4. Résultats sur le test final (hors échantillon, net de coûts)</h2>",
              f"<p>Test final : à partir du {R['t_hold'].date()} (derniers {int(cfg.holdout_frac * 100)} % de chaque série), jamais utilisé pour concevoir ou choisir un modèle. "
              f"Exécution à l'ouverture de la barre suivante ; positions sans levier ; volatilité visée {int(cfg.vol_target * 100)} %.</p>",
              _table(shown), _fig_forest(R), _fig_curves(R)]
    mat = []
    for _, r in t.iterrows():
        row = {"jeu de données": _label(r["symbole"]), "modèle": r["modèle"]}
        for k in CRITERIA:
            row[k] = '<span class="c-ok">✓</span>' if k not in r["criteres_echoues"] else '<span class="c-ko">✗</span>'
        mat.append(row)
    legend = "".join(f"<li><code>{k}</code> — {esc(v)}</li>" for k, v in CRITERIA.items())
    parts += ["<h3>Matrice des critères (fixés avant d'observer les résultats)</h3>", _table(pd.DataFrame(mat)), f"<ul>{legend}</ul>",
              f"<p class='mute'>Seuils : p ajustée &lt; {cfg.alpha}, Sharpe déflaté ≥ {cfg.dsr_min}, au moins {cfg.min_positive_blocks} sous-périodes sur 4 positives, "
              f"meilleure sous-période ≤ {int(cfg.max_block_share * 100)} % du gain total.</p>"]

    # 5. Références + prévision de prédictions ----------------------------------------
    rows = [{"jeu de données": _label(r.dataset.symbol), "référence": n, "Sharpe": _f(d["metrics"]["sharpe"]), "rend. ann.": _pct(d["metrics"]["ann_return"]),
             "vol.": _pct(d["metrics"]["ann_vol"]), "perte max.": _pct(d["metrics"]["max_dd"]), "coûts/an": _pct(d["metrics"]["cost_drag_ann"])}
            for r in R["results"] for n, d in r.refs.items()]
    parts += ["<h2>5. Références simples (test final)</h2>", _table(pd.DataFrame(rows))]
    rows = []
    for r in R["results"]:
        for o in r.outcomes:
            if o.pred:
                rows.append({"jeu de données": _label(r.dataset.symbol), "modèle": o.model, "bonnes directions": _pct(o.pred["directional_accuracy"]),
                             "MAE": f'{o.pred["mae"]:.5f}', "RMSE": f'{o.pred["rmse"]:.5f}', "R² hors éch. vs prévision nulle": _f(o.pred["r2_oos_vs_zero"], 4),
                             "corrélation": _f(o.pred["corr"], 3)})
    parts += ["<h3>Qualité des prévisions (distincte de la qualité de la stratégie)</h3>", _table(pd.DataFrame(rows)),
              '<p class="mute">Un R² hors échantillon ≤ 0 signifie que le modèle ne fait pas mieux que prédire un rendement nul.</p>']

    # 6. Volatilité --------------------------------------------------------------------
    rows = []
    for r in R["results"]:
        row = {"jeu de données": _label(r.dataset.symbol)}
        row.update({k: _f(v, 3) for k, v in r.vol_forecast.items()})
        row["meilleure"] = min(r.vol_forecast, key=r.vol_forecast.get)
        rows.append(row)
    parts += ["<h2>6. Modélisation de la volatilité</h2>", _table(pd.DataFrame(rows)),
              '<p class="mute">Perte QLIKE de la prévision de volatilité de la barre suivante, hors échantillon (plus bas = meilleur). '
              "Le GARCH est estimé une fois sur les premières barres puis figé.</p>"]

    # 7. Régimes -------------------------------------------------------------------------
    rows = []
    for r in R["results"]:
        mom = next(o for o in r.outcomes if o.model == "momentum")
        for _, g in mom.regimes.iterrows():
            rows.append({"jeu de données": _label(r.dataset.symbol), "régime": "calme" if g["régime"] == 0 else "stress",
                         "part des barres": _pct(g["part"]), "rend. ann. (tendance 60 j)": _pct(g["rendement_ann"]), "Sharpe": _f(g["sharpe"])})
    parts += ["<h2>7. Détection de régimes de marché</h2>", _table(pd.DataFrame(rows)),
              '<p class="mute">Régimes de volatilité (mélange gaussien ajusté sur la période de développement uniquement, appliqué sans lissage au test final).</p>']

    # 8. Relations entre actifs ---------------------------------------------------------------
    c = R["cross"]
    br = pd.DataFrame([{"régime": k, "barres": v["barres"], "corrélation moyenne entre marchés": _f(v["corr_moyenne"], 2)} for k, v in c["by_regime"].items()])
    pca = c["pca"]
    ev = pd.DataFrame([{"facteur": f"F{i + 1}", "part de variance expliquée": _pct(v)} for i, v in enumerate(pca["explained_variance_ratio"])])
    loadings = pca["loadings"].round(2).reset_index().rename(columns={"index": "actif"})
    betas = c["betas"].round(2).reset_index()
    parts += ["<h2>8. Relations entre actifs et modèle factoriel</h2>",
              f"<p>Corrélation moyenne entre les 4 marchés : <b>{_f(c['avg_corr'], 2)}</b>. "
              f"Nombre effectif de paris indépendants : <b>{_f(pca['effective_n'], 2)}</b> sur 4 actifs.</p>", _table(br), _table(ev), _table(loadings), _table(betas),
              '<p class="mute">Description statistique du jeu de données : elle n\'est pas utilisée comme signal. La hausse de la corrélation en régime de stress '
              "réduit la diversification au moment où elle serait la plus utile.</p>"]

    # 9. Portefeuilles ---------------------------------------------------------------------------
    p = R["portfolio"]
    shown = pd.DataFrame({"portefeuille": p["portefeuille"], "Sharpe net [IC 95 %]": [f"{_f(a)} [{_f(b)} ; {_f(c_)}]" for a, b, c_ in zip(p["sharpe_net"], p["ic_bas"], p["ic_haut"])],
                          "rend. ann.": p["rend_ann"].map(_pct), "vol.": p["vol_ann"].map(_pct), "perte max.": p["max_dd"].map(_pct)})
    w = R["portfolio_weights"].round(2).reset_index().rename(columns={"index": "portefeuille"})
    parts += ["<h2>9. Portefeuilles multi-marchés</h2>", _table(shown), "<h3>Poids moyens sur le test final</h3>", _table(w),
              '<p class="mute">Poids décidés avec les seules données passées (fenêtre de 250 jours, rééquilibrage mensuel), sans levier ; coûts propres à chaque marché. '
              "Ces portefeuilles sont pré-spécifiés (non sélectionnés après coup) et présentés à titre informatif : aucun test de significativité corrigé n'est appliqué ici.</p>"]

    # 10. Suivi prospectif --------------------------------------------------------------------------
    pp = R["paper"]
    parts += ["<h2>10. Suivi prospectif en simulation et registre infalsifiable</h2>",
              f"<ul><li>Stratégie figée le <b>{pp['cutoff']}</b> ; {pp['n_signals']} signaux rejoués barre par barre avec les seules données disponibles à chaque date.</li>"
              f"<li>{pp['n_rows']} lignes (signaux puis résultats) dans un registre chaîné par hachage : chaîne {'intacte' if ledger_ok else 'ALTÉRÉE'}.</li>"
              f"<li>Altération d'une copie du registre (ligne {pp['tamper']['first_bad_row']}) : {'détectée' if tamper else 'NON détectée'}.</li></ul>",
              '<p class="mute">Ce registre prouve l\'ordre et l\'intégrité des enregistrements en local ; une preuve opposable à un tiers suppose d\'ancrer périodiquement '
              "l'empreinte du dernier bloc auprès d'un service externe d'horodatage.</p>"]

    # 11. Limites ---------------------------------------------------------------------------------------
    parts += ["<h2>11. Limites à garder en tête</h2><ul>",
              "<li>Données <b>simulées</b> : les effets de microstructure, les changements de régime réels et les ruptures structurelles n'y sont que partiellement représentés.</li>",
              "<li>Coûts <b>forfaitaires</b> : pas d'impact de marché ni de limite de capacité ; à calibrer sur les conditions d'exécution réelles.</li>",
              "<li>Données quotidiennes uniquement ; microstructure et intrajournalier restent à construire.</li>",
              "<li>Un verdict « non démontré » ne signifie pas « sans avantage » : l'échantillon peut être trop court pour trancher.</li>",
              "<li>Aucune garantie de rendement : un avantage mesuré dans le passé peut disparaître.</li></ul>"]

    doc = (f'<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f"<title>Rapport de démonstration — moteur multi-marchés</title><style>{CSS}</style></head><body><main>{''.join(parts)}</main></body></html>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)
