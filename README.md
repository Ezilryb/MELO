# MMLab 0.3.0 — laboratoire quantitatif : démontrer (ou ne pas démontrer) un avantage

MMLab apprend des modèles sur des données de marché, **puis cherche à démontrer, sur des données qu'il n'a jamais vues, après coûts et après correction de la sélection**, que l'un d'eux fait mieux que des références simples. Si rien n'est démontré, la bonne sortie est `NO_CHAMPION` ou `INSUFFICIENT_EVIDENCE` : **l'absence de signal est une sortie normale**, pas une erreur à corriger. Aucun ordre réel n'est jamais passé.

> **Les exemples de ce dépôt utilisent des données SYNTHÉTIQUES. Rien ici ne prouve qu'un modèle gagne sur un marché réel.**

## Où en est la livraison au regard des douze critères du cahier des charges

| N° | Critère | État |
|---|---|---|
| 1 | Jeu de données **réel** traçable importé, audité | **NON SATISFAIT.** L'outillage est livré et testé sur des fichiers synthétiques (analyseurs, SHA-256, manifeste, audit, point-in-time, biais de survie) ; **aucune donnée réelle n'a été importée** (pas d'accès réseau ; rien n'a été inventé). À vous de fournir des fichiers : `docs/DATA.md` |
| 2 | Contrat de prédiction exact | Satisfait (`labeling.py`, repris dans chaque rapport) |
| 3 | Tests anti-fuite (prétraitement, variables, labels chevauchants, révisions, disponibilité) | Satisfait pour le code ; non exercé sur de vraies révisions |
| 4 | Walk-forward, purge, embargo, réglage imbriqué, test final verrouillé reproductibles | Satisfait |
| 5 | Références simples et plusieurs familles de modèles, mêmes périodes | Satisfait |
| 6 | Discrimination, calibration, rendement, incertitude, performance nette mesurées séparément | Satisfait |
| 7 | Coûts, benchmarks à risque égal, risque de queue | Satisfait **dans le code** ; les coûts sont des hypothèses de démonstration à calibrer |
| 8 | Essais multiples et tests répétés comptabilisés ; Monte-Carlo justifié | Satisfait (2 280 mondes, intervalles exacts) |
| 9 | Poids des variables, modèles, actifs distincts ; rien choisi en consultant le test final | Satisfait ; le portefeuille n'est validé que sur données synthétiques et un calendrier commun |
| 10 | Prédictions enregistrées avant l'issue puis réconciliées sans modification | Satisfait |
| 11 | Le réentraînement ne promeut que par le protocole | Satisfait |
| 12 | Source, tests, journaux, rapports, manifestes, versions, procédure | **Partiel** : pas de manifeste de données réelles ; journaux **locaux** (pas de service d'intégration continue) |

**La livraison n'est donc pas « aboutie » au sens du cahier des charges tant que le critère 1 n'est pas satisfait.**

## Démarrage rapide

    pip install -r requirements-lock.txt
    python tests/run_tests.py                                        # 102 tests, ≈ 60 s
    python examples/exemple_030.py --out exemple_sortie_030 --mc-dir mc_results   # exemple complet, ≈ 25 s

Avec vos fichiers (voir `docs/DATA.md`) :

    python -m mmlab data-import --file SPY.csv --symbol SPY --market etf --format yahoo --source "…" --license "…" --store data_store
    python -m mmlab data-audit  --store data_store --out audit
    python -m mmlab study       --store data_store --symbol SPY --final-bars 750 --out etude

Résultats à lire dans cet ordre : `audit/data_audit.html` (les données permettent-elles de conclure ?) → `etude/training_report.html` (qu'a appris le système ?) → `etude/validation_report.html` (un avantage est-il **démontré** ?).

## Ce qui est livré

| Livrable demandé | Fichier |
|---|---|
| A. Rapport sur les données | `data_audit.html` / `.json` (`real_data/audit.py`) |
| B. Rapport d'apprentissage | `training_report.html` / `.json` |
| C. Rapport de validation | `validation_report.html` + `validation_summary.json` |
| D. Prédictions | journal chaîné (SQLite) + `predictions.csv` : probabilité brute et calibrée, rendement attendu, intervalle, déficit attendu, coût estimé, exposition simulée, statut, échéance |
| E. Rapport de suivi | `monitoring_report.html` (`monitor.health_board`) |
| Simulations du protocole | `mc_results/` + `montecarlo_report.html` + `docs/MONTE_CARLO.md` |

Exemples complets (synthétiques) : `exemple_sortie_030/`. Protocole détaillé : `docs/PROTOCOL.md` ; formules : `docs/STATISTICS.md` ; reproduction : `REPRODUCE.md` ; changements : `CHANGELOG.md` ; archive du README 0.2.0 : `docs/README_0.2.0.md`.

## Le protocole en une page

1. **Avant de voir un résultat** : contrat de prédiction + tous les seuils sont fixés, hachés, pré-enregistrés.
2. **Développement** : walk-forward purgé ; chaque pli = entraînement → calibration → évaluation ; réglage imbriqué ; candidats logit / arbres / boosting / moyenne / empilement hors pli ; sélection sur le développement seul.
3. **Criblage** : sans candidat prometteur, le test final **n'est pas ouvert**.
4. **Test final verrouillé** : un modèle figé, une seule consultation journalisée, douze critères, coûts de base/défavorables/stress, références (passif, liquidités, règle de tendance), Sharpe déflaté avec le nombre d'essais journalisé.
5. **Décision** tenant compte de la **puissance** : `PROMOTE`, `KEEP_CHAMPION`, `NO_CHAMPION`, `INSUFFICIENT_EVIDENCE`.

## Ce que montrent les simulations (mondes synthétiques ; détail dans `docs/MONTE_CARLO.md`)

| Situation simulée | Mondes | Promus | IC 95 % exact |
|---|---|---|---|
| Aucun signal | 1 000 | **0** | [0 ; 0,4] % |
| Effet disparu avant le test final | 120 | 0 | [0 ; 3,0] % |
| Relation inversée avant le test final | 120 | 0 | [0 ; 3,0] % |
| Changement de régime de volatilité (sans signal) | 200 | 0 | [0 ; 1,8] % |
| Queues très épaisses (sans signal) | 200 | 0 | [0 ; 1,8] % |
| Données dégradées (sans signal) | 80 | 0 | [0 ; 4,5] % |
| Signal **faible** | 80 | 0 | [0 ; 4,5] % |
| Signal **moyen** | 80 | 8 | [4,4 ; 18,8] % |
| Signal **très fort** (≈ Sharpe 4) | 80 | 44 | [43,5 ; 66,2] % |

**Lecture honnête : le protocole est conservateur.** Il ne promeut presque jamais à tort, mais avec un test final de 1 000 barres il ne détecte qu'environ la moitié des signaux *très forts* et presque aucun signal faible ou moyen. C'est un compromis, pas une fatalité. Après une promotion, la CUSUM de suivi met **plusieurs mois** à signaler une disparition ou une inversion de l'avantage (délai médian ≈ 225 à 313 barres) et donne ≈ 11 % de fausses alarmes sur 500 barres : c'est une limite d'information des prédictions quotidiennes binaires, pas un réglage à resserrer.

## Décisions qui vous appartiennent
1. **Longueur du test final et Sharpe « plausible »** (`final_test_bars`, `max_plausible_sharpe`) : ils décident si un verdict ferme est seulement possible. Sur des barres quotidiennes, 500 observations ne détectent qu'un Sharpe annualisé ≈ 1,8 ou plus ; en détecter un de 1 demande plusieurs milliers de barres. L'audit de données vous donne ce chiffre pour chaque jeu de données.
2. **Sévérité des critères** : les plus bloquants pour les signaux forts sont `calibration` et `beats_rule`. Les ajuster est possible, **mais après avoir consulté un test final, cela crée une nouvelle version du protocole et exige un nouveau futur non consulté.**
3. **Coûts** : calibrer `markets.py` sur votre courtier ou plateforme.
4. **Univers, fournisseur et conditions d'utilisation** des données.
5. **Taille de la famille d'hypothèses** (`--family-size`) quand plusieurs actifs ou horizons sont testés ensemble.

## Ce qui n'est pas couvert
- Aucune donnée réelle importée ; coûts non calibrés ; impact de marché, carnet d'ordres, microstructure, refus d'ordres, fiscalité : non modélisés (listés dans chaque rapport).
- Simulations : un actif synthétique, politique allégée (sans gradient boosting), corrélations entre actifs non simulées.
- Portefeuille : calendrier commun exigé ; validé sur données synthétiques seulement.
- Univers et biais de survie : API Python, non branchés sur `data-audit`.
- Multi-marchés étendu (Lot 6) et données intrajournalières : non traités.
- Le cycle de vie 0.2.0 (porte à AUC > 0,5) reste présent pour les artefacts de schéma 1 ; le chemin de référence est `cycle_v3` + protocole.

## Arborescence
`mmlab/` (code) · `tests/` (102 tests, 37 mutations) · `examples/` · `docs/` · `mc_results/` · `exemple_sortie_030/` · `logs/` · `exemple_sortie_cycle/` (exemple 0.2.0).
