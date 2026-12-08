# Le protocole de validation 0.3.0

*Les sections « Paramètres » et les valeurs par défaut sont générées depuis `ProtocolPolicy` (`docs/_build_docs.py`) : elles ne peuvent pas diverger du code.*

## Ce qu'il établit — et ce qu'il n'établit pas

Le protocole répond à UNE question : **le modèle retenu a-t-il un avantage mesurable, net de coûts, sur des données qu'il n'a jamais vues, plus grand que ce que le hasard et la sélection parmi plusieurs essais peuvent produire ?**
Il ne prédit pas le marché, ne garantit aucun rendement futur et ne prouve rien sur des données synthétiques. Un test insuffisamment puissant qui ne démontre rien ne prouve PAS l'absence d'avantage : il rend le verdict `INSUFFICIENT_EVIDENCE`.

## Les étapes

### 0. Avant de voir un résultat
1. **Contrat de prédiction** (`labeling.PredictionContract`) : instant de décision (clôture de la barre i), variables connues, entrée simulée (au plus tôt la barre suivante : `delay_bars ≥ 1` est imposé), sortie à `i + délai + horizon`, cible, règle de coûts. Il est haché.
2. **Politique** (`ProtocolPolicy`) : tous les seuils ci-dessous, hachés avec le contrat et la version du code de protocole → l'**empreinte du protocole**.
3. **Pré-enregistrement** de l'empreinte dans le journal (`TrialLedger.register_protocol`). Sans cela, le test final refuse de s'ouvrir.

### 1. Développement : walk-forward purgé (`validation.make_split`)
- Le temps est coupé en **développement** et **test final**. Les décisions de développement sont celles dont le label est ENTIÈREMENT connu avant le test final (`dev_end = t_lock − purge`) : aucun prix du test final n'y entre.
- Chaque pli = **entraînement → calibration → évaluation**, trois fenêtres consécutives et distinctes. Fenêtre d'entraînement extensible.
- **Purge** déduite du contrat : une ligne n'entre dans une fenêtre que si l'intervalle de son label est terminé avant la première décision de la fenêtre suivante. **Embargo** : paramètre supplémentaire (0 par défaut ; testé à 3).
- **Réglage imbriqué** : les hyperparamètres sont choisis par validation chronologique INTERNE à l'entraînement (3 découpages purgés, perte = log-loss).
- **Calibration** (`calibration.py`) ajustée sur la fenêtre de calibration seule (Platt sur le score standardisé ; l'isotonique est refusé sous 2 000 observations), puis figée.
- Candidats : régression logistique, arbres extrêmement aléatoires, gradient boosting, **moyenne** et **empilement** (`ensemble.py` : poids convexes appris sur les seules prédictions hors pli des plis antérieurs, rappelés vers l'égalité).
- Distribution des rendements (`return_models.py`) : la **mixture** (probabilité de hausse calibrée × lois séparées des hausses et des baisses) donne espérance, quantiles, déficit attendu des deux queues. L'exposition est calculée séparément pour un côté long, un côté court (queue HAUTE) et l'absence d'exposition.

### 2. Sélection et criblage (développement seul)
- Mesure : gain de log-loss contre la fréquence de hausse connue à la date de décision. **Règle de l'écart-type** : on retient le candidat le plus simple parmi ceux qui ne sont pas moins bons que le meilleur d'un écart-type (ordre : logit < arbres < boosting < moyenne < empilement).
- Un ensemble n'est éligible que s'il bat le meilleur modèle seul en log-loss ET en Sharpe net hors pli (l'empilement doit aussi battre la moyenne simple, avec des poids stables).
- **Criblage** : si l'AUC hors pli du candidat n'est pas supérieure à 0,5 au niveau `screen_alpha`, le test final **n'est pas ouvert** — il reste disponible.

### 3. Test final verrouillé
Le modèle retenu est entraîné et calibré AVANT le test final, figé, puis évalué en une seule consultation, journalisée (`LockedTest.open`). Évaluations : coûts de base, **défavorables** (×2) et **stress** (×3) ; références **passif** (à risque ciblé), **liquidités**, **règle de tendance** ; Sharpe avec bootstrap par blocs ; tests appariés ; Sharpe déflaté avec le nombre d'essais journalisé ; PBO en développement.

### 4. Décision

| Statut | Quand |
|---|---|
| `PROMOTE` | tous les critères sont satisfaits (et, s'il existe un champion confirmé, le candidat le bat par un test apparié) |
| `KEEP_CHAMPION` | un champion existe et le candidat ne l'a pas démontré meilleur (le champion est re-validé sur le MÊME test final) |
| `NO_CHAMPION` | pas de champion, aucun candidat démontré, ET le test avait la puissance de détecter un avantage plausible |
| `INSUFFICIENT_EVIDENCE` | pas de champion, aucun candidat démontré, et le test était trop court pour détecter un avantage plausible (ou les données sont insuffisantes) |

## Les douze critères du test final (tous nécessaires)

`data_sufficient` · `discrimination` (AUC ≥ 0,5 + écart minimal, significative) · `calibration` (pas pire que la fréquence connue, ECE bornée, pente positive) · `return_distribution` (couverture honnête de l'intervalle 5–95 %, pas pire que la référence sans information, information de classement positive) · `net_sharpe` (> 0, significatif, coûts de base) · `dsr` (Sharpe déflaté ≥ seuil) · `beats_passive` · `beats_rule` (tests appariés) · `adverse_costs` (Sharpe > 0 à coûts ×2) · `tail_risk` (ES 5 % et drawdown bornés) · `stability` (pas concentré sur un épisode) · `looks` (fenêtre non épuisée par des consultations répétées).
Le scénario *stress* est rapporté mais non bloquant. L'ensemble est un test d'**intersection-union** : le niveau global reste α.

## Essais multiples et tests répétés
- **Tout essai est journalisé**, y compris les rejetés, avec sa raison (`TrialLedger`, SQLite, persistant entre cycles).
- Le **Sharpe déflaté** utilise N = nombre d'essais de stratégie journalisés dans l'étude ; la décision retient la variante la plus exigeante entre la méthode publiée et la variante MAD de la 0.2.0 (`docs/STATISTICS.md`).
- **Tests répétés** : toute consultation d'une fenêtre qui chevauche des consultations antérieures sur le même instrument réduit le niveau : α_eff = α / (1 + consultations chevauchantes) / taille de la famille d'hypothèses.

## Règles de verrouillage du test final
1. Protocole pré-enregistré, sinon refus.
2. Même protocole, même fenêtre : **une seule consultation** (`reproduction=True` permet un rejeu d'audit, signalé, qui ne peut promouvoir aucun modèle).
3. Même contrat, protocole **modifié** depuis une consultation : la nouvelle fenêtre doit commencer **strictement après** la fin de toute fenêtre déjà consultée.
4. Une consultation chevauchante du même protocole est permise mais corrige le niveau des tests (ci-dessus).

## Paramètres (valeurs par défaut)

| Paramètre | Valeur par défaut | Rôle |
|---|---|---|
| `final_test_bars` | `500` | longueur du test final verrouillé (barres) — détermine la puissance |
| `n_folds` | `5` | nombre maximal de fenêtres d'évaluation walk-forward |
| `eval_len` | `126` | barres par fenêtre d'évaluation |
| `cal_len` | `250` | barres de calibration avant chaque évaluation |
| `min_train` | `750` | lignes d'entraînement minimales (après purge) |
| `embargo` | `0` | marge supplémentaire entre la fin des labels d'entraînement et la fenêtre suivante |
| `models` | `['logit', 'et', 'gbm']` | familles de modèles comparées |
| `use_ensembles` | `True` | moyenne et empilement hors pli comparés aux modèles seuls |
| `tune` | `True` | réglage imbriqué des hyperparamètres |
| `et_estimators` | `120` | arbres extrêmement aléatoires : nombre d'arbres |
| `calibration` | `platt` | méthode de calibration (Platt ; l'isotonique est refusé sous 2 000 observations) |
| `return_kinds` | `['uncond', 'ridge', 'mixture', 'qgbm']` | estimateurs de distribution comparés (la mixture sert à l'exposition) |
| `stack_shrink` | `0.5` | rappel des poids d'empilement vers l'égalité |
| `dev_diagnostics` | `True` | importance des variables et IC de pente en développement |
| `alpha` | `0.05` | niveau des tests du test final |
| `screen_alpha` | `0.2` | niveau (large) du criblage en développement : décide seulement d'ouvrir ou non le test final |
| `min_dev_obs` | `500` | observations hors pli minimales |
| `min_test_obs` | `250` | observations minimales du test final |
| `min_n_eff_test` | `150` | observations EFFECTIVES minimales (autocorrélation corrigée) |
| `max_plausible_sharpe` | `1.0` | Sharpe annualisé « plausible » : le test final doit pouvoir le détecter pour conclure à l'absence d'avantage |
| `power` | `0.8` | puissance visée pour ce Sharpe |
| `min_auc_edge` | `0.01` | écart minimal d'AUC au hasard (0,5 + valeur) |
| `ece_max` | `0.08` | erreur de calibration attendue maximale (tranches fiables) |
| `coverage_low` | `0.8` | couverture minimale de l'intervalle 5–95 % (nominal 90 %) |
| `coverage_high` | `0.97` | couverture maximale |
| `dsr_min` | `0.95` | Sharpe déflaté minimal |
| `min_positive_blocks` | `3` | sous-périodes (sur 4) où la performance doit être positive |
| `max_block_share` | `0.6` | part maximale du résultat concentrée sur une sous-période |
| `max_es_ratio` | `1.5` | ES 5 % de la stratégie / ES 5 % du passif à volatilité égale |
| `max_drawdown` | `0.3` | drawdown maximal toléré |
| `max_looks` | `12` | consultations chevauchantes maximales d'une fenêtre |
| `n_boot` | `1000` | rééchantillonnages (test final) |
| `dev_boot` | `300` | rééchantillonnages (développement) |
| `mean_block` | `10` | longueur moyenne des blocs du bootstrap stationnaire |
| `seed` | `0` | graine |
| `thr_mult` | `1.0` | espérance nette requise = thr_mult × coût |
| `vol_target` | `0.1` | volatilité annuelle visée |
| `max_leverage` | `1.0` | plafond d'exposition (1 = aucun levier) |
| `es_budget` | `0.02` | perte moyenne maximale (queue 5 %) d'une barre, en fraction du capital |

## Modifier un seuil
Toute modification de la politique ou du contrat change l'empreinte du protocole. Après une consultation du test final, la règle 3 ci-dessus impose alors un **nouvel avenir non consulté**. Ce n'est pas une formalité : c'est ce qui empêche d'ajuster les seuils jusqu'à ce que le résultat plaise.

## Où est quoi

| Sujet | Module |
|---|---|
| Contrat, intervalles de labels, purge | `labeling.py` |
| Découpage, réglage imbriqué, journal des essais, test verrouillé, sonde de causalité | `validation.py` |
| Calibration, courbes de fiabilité, pente | `calibration.py` |
| Distribution des rendements, exposition long/court/à plat | `return_models.py` |
| Empilement, stabilité des poids de modèles | `ensemble.py` |
| Importance des variables | `importance.py` |
| Scénarios de coûts, capacité | `cost_models.py` |
| Métriques de risque, comparaison à risque égal | `metrics.py` |
| Orchestration et décision | `protocol.py` |
| Artefact déployable et scoring unique | `bundle.py` |
| Cycle de réentraînement | `cycle_v3.py` |
| Portefeuille joint | `portfolio_simulator.py` |
| Suivi, dérives, tableau de santé | `monitor.py` |
| Rapports | `reports.py`, `report_html.py` |
| Données réelles | `real_data/` |
| Simulations du protocole | `montecarlo.py` |
