"""Génère les parties de la documentation qui doivent rester SYNCHRONISÉES avec le code : seuils du protocole et résultats de simulation.

    python docs/_build_docs.py        # écrit docs/PROTOCOL.md (tableau des seuils) et docs/MONTE_CARLO.md (à partir de mc_results/summary.json)
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmlab.protocol import ProtocolPolicy  # noqa: E402

DESC = {
    "final_test_bars": "longueur du test final verrouillé (barres) — détermine la puissance",
    "n_folds": "nombre maximal de fenêtres d'évaluation walk-forward", "eval_len": "barres par fenêtre d'évaluation", "cal_len": "barres de calibration avant chaque évaluation",
    "min_train": "lignes d'entraînement minimales (après purge)", "embargo": "marge supplémentaire entre la fin des labels d'entraînement et la fenêtre suivante",
    "models": "familles de modèles comparées", "use_ensembles": "moyenne et empilement hors pli comparés aux modèles seuls", "tune": "réglage imbriqué des hyperparamètres",
    "et_estimators": "arbres extrêmement aléatoires : nombre d'arbres", "calibration": "méthode de calibration (Platt ; l'isotonique est refusé sous 2 000 observations)",
    "return_kinds": "estimateurs de distribution comparés (la mixture sert à l'exposition)", "stack_shrink": "rappel des poids d'empilement vers l'égalité",
    "dev_diagnostics": "importance des variables et IC de pente en développement", "alpha": "niveau des tests du test final",
    "screen_alpha": "niveau (large) du criblage en développement : décide seulement d'ouvrir ou non le test final", "min_dev_obs": "observations hors pli minimales",
    "min_test_obs": "observations minimales du test final", "min_n_eff_test": "observations EFFECTIVES minimales (autocorrélation corrigée)",
    "max_plausible_sharpe": "Sharpe annualisé « plausible » : le test final doit pouvoir le détecter pour conclure à l'absence d'avantage",
    "power": "puissance visée pour ce Sharpe", "min_auc_edge": "écart minimal d'AUC au hasard (0,5 + valeur)", "ece_max": "erreur de calibration attendue maximale (tranches fiables)",
    "coverage_low": "couverture minimale de l'intervalle 5–95 % (nominal 90 %)", "coverage_high": "couverture maximale", "dsr_min": "Sharpe déflaté minimal",
    "min_positive_blocks": "sous-périodes (sur 4) où la performance doit être positive", "max_block_share": "part maximale du résultat concentrée sur une sous-période",
    "max_es_ratio": "ES 5 % de la stratégie / ES 5 % du passif à volatilité égale", "max_drawdown": "drawdown maximal toléré", "max_looks": "consultations chevauchantes maximales d'une fenêtre",
    "n_boot": "rééchantillonnages (test final)", "dev_boot": "rééchantillonnages (développement)", "mean_block": "longueur moyenne des blocs du bootstrap stationnaire", "seed": "graine",
    "thr_mult": "espérance nette requise = thr_mult × coût", "vol_target": "volatilité annuelle visée", "max_leverage": "plafond d'exposition (1 = aucun levier)",
    "es_budget": "perte moyenne maximale (queue 5 %) d'une barre, en fraction du capital",
}


def policy_table() -> str:
    d = ProtocolPolicy().as_dict()
    rows = ["| Paramètre | Valeur par défaut | Rôle |", "|---|---|---|"]
    rows += [f"| `{k}` | `{v}` | {DESC.get(k, '')} |" for k, v in d.items()]
    return "\n".join(rows)


def mc_doc() -> str:
    s = json.loads((ROOT / "mc_results" / "summary.json").read_text(encoding="utf-8"))
    sc = s["scenarios"]

    def row(n, r):
        p, o = r["promote_rate"], r["final_test_opened_rate"]
        return f"| {r['title']} | {r['n_worlds']} | {p['k']} / {p['n']} | {100 * p['rate']:.1f} % | [{100 * p['ci95'][0]:.1f} ; {100 * p['ci95'][1]:.1f}] % | {100 * o['rate']:.0f} % |"

    head = "| Scénario | Mondes | Promus | Taux | IC 95 % exact | Test final ouvert |\n|---|---|---|---|---|---|"
    fp = [n for n, r in sc.items() if r["truth"] in ("no_effect", "effect_lost")]
    pw = [n for n, r in sc.items() if r["truth"] == "effect" and "monitoring" not in r and n != "costs_underestimated"]
    mon = [n for n, r in sc.items() if "monitoring" in r]
    out = [f"# Simulations de Monte-Carlo du protocole — résultats\n",
           f"*Fichier généré par `docs/_build_docs.py` à partir de `mc_results/summary.json`. Enregistrements produits par le code d'empreinte `{s['records_code_fingerprint']}` (aucun fichier "
           f"de décision n'a changé depuis : voir REPRODUCE.md), protocole `{s['protocol_code_version']}`, graines consécutives à partir de {s['seed0']}, aucune graine sélectionnée.*\n",
           "**Ce que cela décrit** : le comportement du PROTOCOLE sur des mondes SYNTHÉTIQUES (un actif de type cryptomonnaie, barres quotidiennes 7 j/7, 5 113 barres, test final de "
           f"{s['final_test_bars']} barres, politique allégée : régression logistique + arbres extrêmement aléatoires). **Ce que cela ne décrit pas** : des marchés réels.\n",
           "## 1. Fausses promotions (aucun avantage au moment du test)\n", head] + [row(n, sc[n]) for n in fp]
    nz = sc["null"]
    out += ["", f"**Justification des effectifs.** Avec 0 événement, la borne supérieure exacte à 95 % est 1 − 0,05^(1/n) : il faut {nz['worlds_needed_for_1pct_bound_with_zero_events']} mondes pour "
            f"la garantir sous 1 %. Le scénario sans signal en compte {nz['n_worlds']} → borne {100 * nz['promote_rate']['ci95'][1]:.2f} %. Les autres scénarios (80 à 200 mondes) donnent des bornes "
            "plus larges : elles bornent le taux, elles ne démontrent pas son absence.\n",
            "Les deux scénarios « effet perdu avant le test » sont instructifs : le développement voit l'effet (le test final est ouvert dans ~98 % des mondes), et c'est le test final verrouillé qui "
            "l'écarte — 0 promotion sur 120 dans chaque cas.\n",
            "## 2. Détection d'un avantage réel (puissance)\n", head] + [row(n, sc[n]) for n in pw]
    for n in pw:
        b = list(sc[n]["blocking_criteria_among_opened_not_promoted"].items())[:5]
        out.append(f"\n*{sc[n]['title']} — critères qui bloquent le plus (test ouvert, non promu) :* " + ", ".join(f"`{k}` ({v})" for k, v in b))
    out += ["", "**Lecture honnête.** Le protocole est CONSERVATEUR : pour un signal très fort (≈ Sharpe 4, AUC ≈ 0,7) il ne promeut qu'environ la moitié des mondes avec un test final de 1 000 barres ; "
            "pour un signal faible il ne conclut jamais, pour un signal moyen presque jamais. C'est le prix d'un taux de fausses promotions quasi nul. Les critères qui bloquent le plus les signaux "
            "forts sont `calibration` et `beats_rule` (test apparié contre la règle de tendance, peu puissant sur 1 000 barres) : ce sont des CHOIX de politique, ajustables, mais tout ajustement après "
            "avoir vu des résultats crée une nouvelle version du protocole et exige un nouveau test final jamais consulté.\n"]
    c = sc.get("costs_underestimated")
    if c:
        be = c["breakeven_cost_multiple_of_promoted"]
        out += ["## 3. Coûts réels sous-estimés\n", f"Coûts réels = ×8 les coûts modélisés (le protocole teste ×2 et ×3). Promotions dangereuses (Sharpe réel ≤ 0) : "
                f"{c['unsafe_promotions_true_net_sharpe_le_0']['k']} / {c['unsafe_promotions_true_net_sharpe_le_0']['n']}. Multiple de coûts supporté par les modèles promus : médiane ×{be['median']:.0f}, "
                f"minimum ×{be['min']:.0f}. Un signal assez fort pour être promu supporte de forts surcoûts ; ce résultat ne dit rien d'un avantage marginal, que le protocole ne promeut pas.\n"]
    rows = ["| Scénario | Promus suivis | Alarmes CUSUM | Délai médian [Q1 ; Q3] (barres) | Dérive de relation | Rendement net dégradé |", "|---|---|---|---|---|---|"]
    for n in mon:
        m, d = sc[n]["monitoring"], sc[n]["monitoring"]["delay_bars"]
        rows.append(f"| {sc[n]['title']} | {m['n_promoted_with_monitor']} | {m['alarm_rate']['k']} / {m['alarm_rate']['n']} | "
                    f"{('%.0f [%.0f ; %.0f]' % (d['median'], d['p25'], d['p75'])) if d else '—'} | {m['relationship_drift_flag_rate']['k']} / {m['relationship_drift_flag_rate']['n']} | "
                    f"{m['net_deterioration_flag_rate']['k']} / {m['net_deterioration_flag_rate']['n']} |")
    out += ["## 4. Suivi après la promotion (500 barres)\n"] + rows + [
        "", "Quand l'avantage persiste, la CUSUM donne environ 11 % de fausses alarmes sur 500 barres (son niveau nominal de 5 % vaut pour un horizon de 250 barres). Quand l'avantage disparaît ou "
        "s'inverse, le délai médian de détection est de **plusieurs mois** (≈ 225 barres pour une inversion, ≈ 313 pour une disparition). Une banque de CUSUM à plusieurs échelles et une CUSUM sur les "
        "rendements nets ont été essayées sur quelques mondes (exploratoire, non conservées) : elles ne détectaient pas plus vite. Le rapport signal/bruit d'une prédiction binaire quotidienne est faible, "
        "même après une inversion complète de la relation : c'est une limite d'INFORMATION, pas un réglage à resserrer. Les tests par fenêtre (dérive de relation, rendement net) confirment à la fin de la période.\n",
        "## 5. Limites\n", "- Mondes synthétiques ; un seul actif ; politique allégée ; corrélations entre actifs non simulées.",
        "- 12 scénarios sur 13 comptent entre 80 et 300 mondes : les intervalles sont larges.", "- Détection/délai calculés sur les seuls mondes promus.",
        "- La simulation a été interrompue par un redémarrage du conteneur et reprise par tranches : le déterminisme par graine rend le résultat identique à une exécution continue.\n"]
    return "\n".join(out)


def protocol_doc() -> str:
    return (ROOT / "docs" / "_protocol_prose.md").read_text(encoding="utf-8").replace("<!--POLICY_TABLE-->", policy_table())


if __name__ == "__main__":
    (ROOT / "docs" / "MONTE_CARLO.md").write_text(mc_doc(), encoding="utf-8")
    (ROOT / "docs" / "PROTOCOL.md").write_text(protocol_doc(), encoding="utf-8")
    print("docs/MONTE_CARLO.md et docs/PROTOCOL.md écrits")
