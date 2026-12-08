"""Rapport HTML autonome de la démonstration du cycle de vie (graphiques intégrés en base64)."""
from __future__ import annotations

import html
from datetime import datetime

import numpy as np
import pandas as pd

from .reporting import CSS, _f, _img, _pct, _table

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

DECISIONS = {
    "promoted": "Promu", "kept_confirmed": "Champion conservé (confirmé)", "kept_unconfirmed": "Champion conservé — NON confirmé",
    "no_champion": "Aucun modèle déployé", "skipped": "Ignoré", "no_candidate": "Aucun candidat", "not_due": "Pas d'échéance",
}
CHECKS = {
    "observations_suffisantes": "assez d'observations", "sharpe_net": "Sharpe net significatif", "dsr": "Sharpe déflaté",
    "bat_passif": "bat le passif", "bat_regle": "bat la règle simple", "couts_x2": "tient à coûts ×2", "stabilite": "stable par sous-périodes",
    "qualite_prediction": "AUC > 0,5", "bat_champion": "bat le champion", "fenetre_non_epuisee": "fenêtre non épuisée",
}
STATUS = {"ok": "OK", "warning": "Alerte", "degraded": "Dégradé", "insufficient_data": "Trop tôt", "no_champion": "Pas de champion"}


def _e(x) -> str:
    return html.escape(str(x))


def _verdict_badge(v: str) -> str:
    return f'<span class="badge {"b-ok" if v == "VALIDÉ" else "b-ko"}">{_e(v)}</span>'


def _fails(failed: list) -> str:
    return "" if not failed else f'<div class="mute">{_e(", ".join(CHECKS.get(f, f) for f in failed))}</div>'


def _cycles_table(a: dict) -> str:
    rows = []
    for c in a["cycles"]:
        cand = "".join(f'<div><b>{_e(x["kind"])}</b> {_verdict_badge(x["verdict"])} Sharpe {_f(x["sharpe"], 1)} · AUC {_f(x["auc"], 3)}{_fails(x["failed"])}</div>'
                       for x in c["candidates"].values()) or "—"
        rv = c.get("champion_revalidation")
        rev = f'{_verdict_badge(rv["verdict"])}{_fails(rv["failed"])}' if rv else "—"
        champ = (c["champion_after"] or "—").split("@")[-1]
        rows.append({"Date": c["date"], "Décision": f'<b>{DECISIONS.get(c["decision"], c["decision"])}</b><div class="mute">{_e(c.get("cycle_reason") or "")}</div>',
                     "Candidats (fenêtre de validation jamais vue)": cand, "Re-validation du champion": rev, "Champion après": champ})
    return _table(pd.DataFrame(rows))


def _versions_table(a: dict) -> str:
    rows = [{"Version": v["version_id"].split("@")[-1], "Type": v["kind"], "Hyperparamètres": _e(v["params"]), "Entraîné jusqu'au": (v["train_end"] or "")[:10],
             "Statut": v["stage"], "Validation": _verdict_badge(v["verdict"]) if v["verdict"] else "—", "Confirmé": "oui" if v["confirmed"] else "non"}
            for v in a["versions"] if v["stage"] in ("champion", "archived") or v["verdict"] == "VALIDÉ"]
    return _table(pd.DataFrame(rows)) if rows else '<p class="mute">Aucune version n\'a franchi la validation.</p>'


def _fig_asset(a: dict, shift: str | None):
    cur = a["curves"]
    health = [h for h in a["health"] if h.get("auc") is not None]
    fig, ax = plt.subplots(3, 1, figsize=(10, 8.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2, 1.2]})
    d = pd.to_datetime(cur["dates"])
    ax[0].plot(d, 100 * (1 + np.array(cur["strategy"])), lw=1.6, label="positions émises (net de coûts, volatilité ciblée à 10 %)")
    ax[0].plot(d, 100 * (1 + np.array(cur["passive"])), lw=1.2, ls="--", label="passif (même période, volatilité non ramenée à la même)")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("valeur de 100 investis\n(échelle log)")
    ax[0].legend(loc="upper left", fontsize=8)
    for c in a["cycles"]:
        if c["decision"] == "promoted":
            for axx in ax:
                axx.axvline(pd.Timestamp(c["date"]), color="tab:green", lw=0.8, alpha=0.7)
        elif c["decision"] == "kept_unconfirmed":
            for axx in ax:
                axx.axvline(pd.Timestamp(c["date"]), color="tab:red", lw=1.6, alpha=0.85, ls="--")
    if shift:
        for axx in ax:
            axx.axvline(pd.Timestamp(shift), color="black", lw=1.2, ls=":")
        ax[0].text(pd.Timestamp(shift), ax[0].get_ylim()[1], " effet injecté supprimé", va="top", fontsize=8)
    hd = pd.to_datetime([h["date"] for h in health])
    ax[1].plot(hd, [h["auc"] for h in health], "o-", ms=3, lw=1)
    ax[1].axhline(0.5, color="gray", lw=0.8)
    ax[1].set_ylabel("AUC réalisée\n(depuis la promotion)")
    cu = [h for h in a["health"] if h.get("cusum_available")]
    if cu:
        cd = pd.to_datetime([h["date"] for h in cu])
        ax[2].plot(cd, [h["cusum_last"] for h in cu], "o-", ms=3, lw=1, label="statistique CUSUM")
        ax[2].plot(cd, [h["cusum_h"] for h in cu], color="tab:red", lw=1, ls="--", label="seuil d'alerte")
        ax[2].legend(loc="upper left", fontsize=8)
    ax[2].set_ylabel("CUSUM")
    ax[0].set_title("Traits verts : promotion · traits rouges : champion non confirmé · pointillé noir : fin de l'effet injecté", fontsize=9)
    fig.tight_layout()
    return fig


def render_lifecycle_report(R: dict, path) -> None:
    shift = R["config"].get("shift")
    parts = [
        f"<!doctype html><html lang='fr'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>MMLab — cycle de vie des modèles</title><style>{CSS}</style></head><body><main>",
        "<h1>Cycle de vie des modèles</h1>",
        f"<p class='mute'>Entraînement → validation → sauvegarde → prédiction → suivi → réentraînement · mode {_e(R['mode'])} · graine {R['seed']} · "
        f"{R['seconds']:.0f} s · généré le {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>",
        "<div class='banner'><b>Simulation sur données synthétiques, en temps simulé.</b> L'effet injecté dans le premier actif est <b>volontairement fort</b> "
        "pour que la promotion soit observable : ce n'est pas une estimation de ce que le système ferait sur de vrais marchés, où les effets sont faibles "
        "et où la validation, conservatrice par construction, ne promouvra le plus souvent aucun modèle. Il s'agit d'<b>un seul tirage</b> : ses résultats "
        "ne se généralisent pas (la fréquence de promotion sur de nombreux tirages est donnée dans le README). Aucune prédiction n'est une garantie.</div>",
    ]
    kpis = []
    for a in R["assets"]:
        n_prom = sum(c["decision"] == "promoted" for c in a["cycles"])
        fin = a["final_health"]
        kpis.append(f"<div class='kpi'><span class='mute'>{_e(a['symbol'])}</span><b>{a['n_predictions']}</b>prédictions émises · {n_prom} promotion(s) · "
                    f"{len(a['cycles'])} cycle(s)<div class='mute'>statut final : {STATUS.get(fin['status'], fin['status'])} — {_e((fin.get('reasons') or [''])[0])}</div></div>")
    parts.append("<div class='kpis'>" + "".join(kpis) + "</div>")
    for a in R["assets"]:
        parts.append(f"<h2>{_e(a['symbol'])} — {_e(a['title'])}</h2><p class='mute'>Vérité connue (données fabriquées) : {_e(a['truth'])}. Marché : {_e(a['market'])}.</p>")
        parts.append("<h3>Décisions à chaque cycle</h3>" + _cycles_table(a))
        if a["n_predictions"] and plt is not None and a["curves"]:
            parts.append("<h3>Prédictions émises, résultat réalisé et suivi</h3>" + _img(_fig_asset(a, shift if a["symbol"] == "CRYPTO_REGIME" else None)))
            s = a["strategy"]
            parts.append(f"<p>Sur {s.get('n_obs', 0)} barres, le Sharpe net des positions émises vaut <b>{_f(s.get('sharpe'))}</b> "
                         f"(IC 95 % : {_f(s.get('ci_low'))} à {_f(s.get('ci_high'))}) contre <b>{_f(s.get('passive_sharpe'))}</b> pour le passif ; "
                         f"rendement annualisé {_pct(s.get('ann_return'))}, perte maximale {_pct(s.get('max_dd'))}. Le passif n'est pas ramené à la même "
                         f"volatilité : comparez les Sharpe, pas les courbes. Ces chiffres décrivent ce tirage, pas la performance attendue.</p>")
        elif not a["n_predictions"]:
            parts.append("<p><b>Aucune prédiction émise</b> : aucun modèle n'a franchi la validation à aucun des cycles. C'est le comportement attendu "
                         "sur un actif sans effet, et il est enregistré comme tel plutôt que masqué par un modèle « qui prédit quand même ».</p>")
        parts.append("<h3>Versions de modèles retenues ou archivées</h3>" + _versions_table(a))
        ig = a["integrity"]
        parts.append(f"<p class='mute'>Registre des prédictions : {ig['n_ledger_rows']} lignes, chaîne de hachage {'intacte' if ig['ledger_chain_ok'] else 'ALTÉRÉE'} · "
                     f"artefacts de modèles : {'conformes' if ig['artifacts_ok'] else 'NON CONFORMES'} (empreinte SHA-256). "
                     f"Les horodatages du registre sont l'heure réelle d'écriture ; la date simulée est le champ <code>asof</code>.</p>")
    t = R["tamper"]
    parts.append("<h2>Une altération est-elle détectée ?</h2><p>Essais sur des <i>copies</i> : un octet d'un artefact de modèle est modifié ; "
                 "le contenu d'une prédiction déjà enregistrée est modifié.</p><ul>"
                 f"<li>artefact altéré détecté : <b>{'oui' if t.get('artefact_altere_detecte') else 'non / non testé'}</b></li>"
                 f"<li>prédiction modifiée détectée : <b>{'oui' if t.get('prediction_modifiee_detectee') else 'non / non testé'}</b></li></ul>")
    parts.append("<h2>Ce que ce rapport ne montre pas</h2><ul>"
                 "<li>Le suivi (CUSUM) est calibré pour ne pas déclencher de fausse alerte (5 % sur 250 observations) : avec un signal faible par observation, "
                 "il met de l'ordre d'un an à détecter la disparition d'un effet. Le réentraînement périodique, qui re-valide le champion, est le filet de sécurité.</li>"
                 "<li>La détection de dérive des variables repère un changement de leur <i>distribution</i> ; elle ne voit pas un changement de leur "
                 "<i>relation</i> avec le rendement (ici, la disparition de la tendance) : ce sont deux phénomènes distincts.</li>"
                 "<li>Une fenêtre de validation de deux ans ne voit pas un changement de régime survenu dans les derniers mois : un modèle peut être promu juste après la fin d'un effet.</li>"
                 "<li>La probabilité de fausse promotion s'accumule avec le nombre de cycles (tests séquentiels) ; le suivi des prédictions réelles est ce qui la contrôle.</li></ul>")
    parts.append("</main></body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(parts))
