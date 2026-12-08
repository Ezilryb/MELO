# Modèle commun 0.4.0 — un seul modèle par classe d'actifs

## En une page

* **Un modèle « crypto »** apprend sur **tous** les marchés crypto du dépôt de données (cent ou plus) ; **un modèle « forex »** fera de même pour le forex ; les ETF suivront. Les actions sont laissées de côté (il faudrait lire des comptes rendus, des dividendes).
* **Le modèle existe toujours.** Après chaque entraînement il est conservé et reste utilisable. Ce que le protocole décide, c'est seulement s'il est **confirmé** (avantage démontré, donc positions simulées autorisées) ou **non confirmé** (probabilités données *pour information*, position simulée à plat).
* **La courbe d'apprentissage existe toujours**, même quand il n'y a rien à trouver sur la direction. Une courbe plate se lit « ces données ne contiennent rien de généralisable pour cette tâche », pas « il ne s'est rien passé ».
* **Rien n'est truqué pour faire monter une courbe.** Si la direction du prix n'est pas prévisible avec ces données, la courbe de direction reste autour de 0,5 — et le modèle le dit. En revanche l'*agitation* du marché (la volatilité) est presque toujours apprenable : c'est une vraie compétence, mesurée honnêtement, et elle sert à dimensionner le risque et à tracer l'intervalle de prédiction.

## Pourquoi l'ancien modèle « ne détectait rien »

1. **Un modèle par marché.** Chaque cryptomonnaie était apprise seule, sur son propre historique, souvent court : trop peu de données pour qu'un avantage faible émerge du bruit.
2. **Un seuil d'entrée par marché** (environ 2 200 barres quotidiennes) : seuls les marchés très anciens étaient acceptés à l'importation.
3. **Un criblage éliminatoire.** Quand l'AUC hors pli ne dépassait pas 0,5, rien n'était enregistré : aucun modèle, aucune prédiction, une courbe d'« intelligence » à plat. Tout l'apprentissage était jeté.

Le modèle commun corrige ces trois points. Il ne corrige pas — et ne doit pas corriger — le fait que **prédire la direction d'un marché liquide est très difficile**.

## Comment le modèle apprend

**Le panel.** Toutes les lignes (marché, jour) de tous les marchés de la classe d'actifs. Chaque variable est **normalisée par la volatilité propre du marché** : un mouvement de « 1,5 écart-type » a le même sens pour Bitcoin et pour une petite crypto. C'est ce qui permet à un seul modèle d'apprendre sur tous. Aucune variable n'identifie le marché (ni symbole, ni prix en niveau).

**41 variables**, toutes calculées uniquement avec le passé : rendements sur 1 à 60 jours, volatilité et amplitude des bougies, forme de la bougie, moyennes mobiles, RSI, bandes, position dans l'intervalle récent, volume (absent pour certains marchés : toléré), asymétrie, autocorrélation, calendrier. Une **sonde de causalité** le vérifie mécaniquement à chaque entraînement : elle recalcule chaque variable sur un historique tronqué et exige exactement la même valeur qu'avec l'historique complet.

**Trois têtes**, entraînées sur les mêmes variables :

| Tête | Rôle | Ce qu'on en attend |
|---|---|---|
| Direction, régression logistique | référence simple, difficile à surajuster | probabilité de hausse |
| Direction, arbres (gradient boosting, peu profond, très régularisé) | relations non linéaires | probabilité de hausse |
| Volatilité (arbres) | amplitude de la barre suivante | échelle des mouvements, intervalle 5–95 %, taille du risque |

La probabilité de hausse est **calibrée** (une probabilité annoncée de 52 % doit se réaliser environ 52 fois sur 100) sur une fenêtre distincte de l'entraînement. Sans signal, elle reste près de la fréquence de hausse : c'est la réponse honnête, pas une panne.

**Candidats.** `logit`, `gbm` et `avg` (moyenne des deux) sont comparés hors échantillon ; la **règle de l'écart-type** retient le plus simple parmi ceux qui ne sont pas moins bons que le meilleur d'un écart-type. Chaque candidat est un **essai compté** pour le Sharpe déflaté : les essais s'additionnent d'une séance à l'autre **dans le même espace de travail** (repartir d'un espace propre remet le compteur à zéro ; la commande `demo` le fait elle-même à chaque exécution).

## La courbe d'apprentissage : où la voir, comment la lire

* **En direct** (onglet Entraînement) : le graphique « AUC des essais au fil de l'entraînement » trace d'abord la direction palier par palier (AUC de validation à 20, 40, 60… rounds), puis les plis de validation glissante.
* **Après coup** (onglet Statistiques, et `validation_report.html`) : cinq courbes, toujours présentes.

| Courbe | Ce qu'elle montre |
|---|---|
| Direction : perte d'entraînement et de validation | si les deux baissent, le modèle apprend ; si seule celle d'entraînement baisse, il **mémorise** (surajustement) |
| Direction : AUC − 0,5 en validation | la vraie compétence de direction, en points de % |
| Volatilité : R² au fil des rounds | ce que le modèle apprend de l'agitation du marché, comparé à la « persistance naïve » (demain ≈ la moyenne récente) |
| Selon la quantité de données vues | plis successifs, de plus en plus de données : *plus de données aident-elles ?* |
| D'une séance à l'autre | l'évolution quand le panel grandit (un marché de plus, une semaine de plus) |

Un modèle qui n'apprend rien de la direction est **volontairement tenu court** (20 rounds) : il ne garde pas des arbres qui mémorisent du bruit.

## Apprentissage ≠ preuve : les quatre statuts

| Statut (libellé de l'interface) | Sens | Modèle conservé ? | Position simulée |
|---|---|---|---|
| `PROMOTE` « modèle promu » | les 12 critères du test final sont satisfaits | oui, **confirmé** | autorisée |
| `INSUFFICIENT_EVIDENCE` « preuves insuffisantes » | modèle appris, **aucun avantage démontré** | **oui**, non confirmé | à plat ; probabilité donnée pour information |
| `KEEP_CHAMPION` « champion conservé » | le modèle en place n'a pas été battu | oui (l'ancien) | selon sa confirmation |
| `NO_CHAMPION` « aucun champion » | pas assez de données pour entraîner quoi que ce soit | non | aucune prédiction |

Un modèle confirmé **n'est jamais remplacé à la légère** : un nouveau modèle ne le remplace que s'il démontre mieux (test apparié). Un modèle non confirmé est remplacé par le plus récent, sauf s'il est nettement moins bon sur la fenêtre finale.

## Le protocole (inchangé dans son esprit, adapté à un panel)

1. **Fenêtres communes à tous les marchés** : `[ajustement][calibration][purge][TEST FINAL]`. Une même date de coupure pour tout le monde : un krach touche presque toutes les cryptos le même jour, un marché ne peut pas être « en test » pendant qu'un autre est « en entraînement » à la même date. Une **purge** sépare les fenêtres (l'étiquette d'une ligne n'est connue qu'à l'ouverture de la barre `t + délai + horizon`).
2. **Validation glissante** : le même procédé refait sur plusieurs plis successifs, hors échantillon.
3. **Criblage** : la direction est-elle au-dessus du hasard hors pli (seuil large, 20 %) ? Sinon la fenêtre finale **n'est pas ouverte** : elle reste intacte. Le criblage ne décide plus de l'existence du modèle, seulement de la consultation de la fenêtre finale, qui ne se consulte pas à volonté.
4. **Test final verrouillé** : une consultation, journalisée. Douze critères préétablis : données suffisantes ; discrimination ; calibration ; distribution des rendements ; Sharpe net de coûts ; Sharpe déflaté ; bat le passif ; bat une règle de tendance simple ; coûts doublés ; risque de queue ; stabilité (dans le temps **et sur les marchés**) ; budget de consultations.
5. **Les observations indépendantes sont les DATES, pas les lignes.** Toutes les incertitudes sont calculées par blocs de dates. Mesuré sur 60 mondes simulés **sans aucun avantage** où les marchés bougent ensemble : un test « par lignes » déclare un avantage dans 14 cas sur 60 ; le test par blocs de dates, dans 3 sur 60 (le seuil de 5 % visé).
6. **Coûts réalistes** : commissions, demi-écart, glissement, coût de détention (financement, swap) ; rotation réelle (on ne paie que quand la position change) ; scénarios à coûts doublés et triplés.

## Utilisation avec l'interface (sans la modifier)

1. **Constituer l'univers.** Dans une invite de commandes :
   `python -m mmlab universe --top 100 --store "$env:APPDATA\MMLabUI\models\crypto\store"` (PowerShell ; `%APPDATA%` sous cmd.exe)
   (les 100 marchés USDT les plus échangés de Binance ; les stables, jetons enveloppés et jetons à levier sont écartés ; la bougie du jour est écartée ; reprise automatique si interrompu). Pour le forex : un fichier CSV quotidien par paire dans un dossier, puis `python -m mmlab data-import-dir --dir "C:\Users\VOTRE_NOM\Documents\forex" --market fx --format yahoo --source "Yahoo Finance" --license "usage personnel" --store "$env:APPDATA\MMLabUI\models\forex\store"` (formats : `yahoo`, `stooq`, `fx_bidask`, `generic`).
2. **Entraîner une fois**, dans l'interface (onglet Entraînement, n'importe quel marché de l'univers, par exemple Bitcoin) : le modèle commun est entraîné sur **tous** les marchés du dépôt. Compter une à quelques minutes pour cent marchés.
3. **Prédire** : n'importe quel marché de l'univers ; un marché que le modèle n'a pas appris est prédit mais **jamais confirmé** (position à plat).
4. **Chaque nouveau marché** ajouté au dépôt, ou chaque jour de données de plus, déclenche à l'entraînement suivant une nouvelle séance (nouvelle version, historique d'apprentissage prolongé). Relancer sans rien de nouveau ne refait rien : « séance déjà réalisée à l'identique », et la fenêtre finale n'est pas consultée une seconde fois.

> Entraîner marché par marché, juste après chaque téléchargement, fonctionne mais refait un entraînement complet à chaque fois. Mieux vaut constituer l'univers d'abord, entraîner ensuite.

## Ligne de commande

```
python -m mmlab doctor                            # quel Python, quelles bibliothèques, dossier accessible en écriture
python -m mmlab demo --signal 0.0 --assets 24     # démonstration SYNTHÉTIQUE, aucun réseau (contrôle négatif)
python -m mmlab demo --signal 0.6 --assets 24     # idem avec un avantage planté (contrôle positif)
python -m mmlab universe --top 100 --store DEPOT
python -m mmlab study --store DEPOT --market crypto --out ESPACE   # options : --fast, --final-bars 500
python -m mmlab predict --store DEPOT --workspace ESPACE --symbol BTCUSDT
python -m mmlab status --workspace ESPACE --market crypto
python -m mmlab data-import / data-import-dir / data-verify / data-audit   # (DEPOT = dossier des données, ESPACE = espace de travail)
```

## Forex, ETF, actions

* **Crypto** et **forex** : pris en charge (calendriers, coûts et financement propres à chaque marché).
* **ETF** : le moteur fonctionne (calendrier d'actions, vente à découvert interdite) mais les dividendes et fractionnements ne sont pas gérés : **à n'utiliser qu'avec des données ajustées**, à valider avant de s'y fier.
* **Actions** : hors périmètre pour l'instant, comme convenu.

## Ce que ce modèle ne fait pas, et les précautions

* **Biais du survivant.** « Les 100 marchés les plus échangés aujourd'hui » ne contient que des survivants, souvent devenus liquides après une forte hausse. Les résultats sont plausiblement **trop beaux**. Les rapports le rappellent.
* **Des avantages faibles et changeants.** Sur de vraies données quotidiennes, attendez-vous à une AUC de direction proche de 0,50 à 0,52 et à une volatilité nettement apprenable. **Une AUC hors pli au-dessus de 0,55 sur de vraies données est suspecte** : chercher d'abord une fuite, un biais du survivant ou un défaut de données avant de se réjouir.
* **Aucun ordre réel, aucun levier.** Les positions sont simulées ; la taille vise une volatilité annuelle de 10 % par marché, sans levier.
* **Pas de garantie.** Une probabilité de 52 % n'est pas une certitude ; un modèle confirmé aujourd'hui peut cesser de l'être (changement de régime) — c'est pourquoi la confirmation est refaite à chaque séance qui ouvre la fenêtre finale.
* **Coûts non modélisés** : impact de marché, carnet d'ordres, refus d'ordres, fiscalité.

## Paramètres utiles (`ProtocolPolicy`, dans `mmlab/protocol.py`)

`final_test_bars` (500 dates par défaut, plafonné à 30 % de l'histoire commune) · `n_folds` (5) · `min_assets` (5) · `alpha` (0,05) · `screen_alpha` (0,2) · `vol_target` (10 %/an par marché) · `max_leverage` (1) · `es_budget` (2 %) · `nonregression_tol`. À fixer **avant** de voir un résultat.

## Plan du code

`panel.py` (panel, fenêtres) · `feature_engineering.py` (variables, cibles, sonde de causalité) · `learner.py` (trois têtes, courbes) · `evidence.py` (statistiques par dates, coûts, 12 critères) · `cycle_v3.py` (une séance) · `predict.py` · `reports.py` · `validation.py` (journal des essais) · `model_registry.py` (versions, empreintes SHA-256) · `registry.py` (journal de prédictions chaîné) · `universe.py` · `synthetic.py` (marchés fabriqués pour tester la mécanique) · `real_data/` (importation, audit — inchangés sauf la règle de suffisance de l'audit : un marché n'a plus besoin de ~2 200 barres à lui seul).

## Tests

`python tests_040/run_tests.py` — 121 tests, de 3 à 8 minutes selon l'ordinateur : anti-fuite (une variable « tricheuse » est détectée), fenêtres disjointes et purgées, apprentissage sur marchés synthétiques **sans signal** (le modèle ne doit rien inventer) et **avec signal** (il doit le retrouver), taux de faux positifs, coûts, séances complètes, prédiction sans regard vers l'avenir, univers Binance (réseau simulé), les **bougies de 4 heures**, la **campagne reprenable** (pause, arrêt brutal, reprise sans rien refaire), et le **pont de l'interface** non modifié qui pilote le nouveau modèle. Les tests s'appuient sur des marchés **synthétiques** : ils prouvent la mécanique, pas l'existence d'un avantage sur les marchés réels.
