> **Archive : README de la version 0.2.0.** Il décrit le cycle de vie 0.2.0 (porte de validation à AUC > 0,5), qui reste présent pour les artefacts de schéma 1. Le chemin de référence de la 0.3.0 est le protocole (`docs/PROTOCOL.md`). Les libellés « AUC » de ce document sont corrigés dans `docs/STATISTICS.md` : l'AUC mesure la discrimination, pas la qualité des probabilités.

# MMLab — laboratoire quantitatif multi-marchés (recherche, validation, prédiction)

Un laboratoire qui **entraîne** des modèles sur l'historique, **vérifie** sur des données qu'ils n'ont jamais vues qu'ils font mieux que des
références simples (coûts compris), **sauvegarde** les versions retenues, **prédit** sur les nouvelles données, **mesure ses propres erreurs**,
détecte une éventuelle dégradation et **réentraîne** sans jamais remplacer un modèle par un autre qui ne passe pas la même validation.
Les règles propres à chaque marché (actions/ETF, forex, cryptomonnaies, futures) s'appliquent sur un moteur commun.

> **Statut : recherche et simulation uniquement.** Aucun ordre réel n'est exécuté. Les démonstrations portent sur des **données synthétiques** :
> elles valident la mécanique du système, pas la rentabilité d'une stratégie. Les prédictions sont des estimations **probabilistes**, jamais des
> garanties. Rien ici ne constitue un conseil en investissement.

## Ce qui change en 0.2.0

Les versions 0.1.x étaient un **moteur de recherche** : elles testaient des stratégies et rendaient un verdict, mais ne conservaient aucun modèle,
ne produisaient pas de prédictions sur des données nouvelles (leur suivi prospectif rejouait des barres déjà connues avec une stratégie figée),
ne mesuraient pas leurs erreurs dans le temps et ne réentraînaient rien. La 0.2.0 ajoute le **cycle de vie complet** d'un modèle, sans changer le
comportement du moteur de recherche : ses 16 tests d'origine, y compris le tirage de référence, passent à l'identique.

## Démarrage rapide

```bash
python -m venv .venv && source .venv/bin/activate     # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python tests/run_tests.py                              # 33 tests (~35 s)
python tests/mutation_check.py                         # les tests détectent-ils de vrais défauts ? (~30 s)
python -m mmlab lifecycle --out sortie_cycle --fast    # cycle de vie complet en temps simulé (~2 min) → rapport_cycle.html
python -m mmlab lifecycle --out sortie_cycle           # version complète : 6 ans simulés (~5 min)
python examples/cycle_csv.py                           # le cycle au jour le jour sur un fichier CSV qui s'allonge
python examples/calibration_cycle.py --draws 24 --strength 0.5 --halflife 20   # fréquence de promotion (voir plus bas)
python -m mmlab demo --out sortie_demo                 # étude de recherche de la Phase 8 + rapport HTML
```

Ouvrir `sortie_cycle/rapport_cycle.html` (ou `sortie_demo/rapport_demo.html`) dans un navigateur. Un rapport d'exemple est fourni dans `exemple_sortie_cycle/`.

**Versions testées.** Linux : Python 3.12, numpy 2.5, pandas 3.0, scipy 1.18, scikit-learn 1.9, matplotlib 3.11, joblib 1.6 (33 tests, démonstrations complètes).
Windows : la 0.1.x y avait été testée (Python 3.13, numpy 2.5, pandas 3.1, scipy 1.18, scikit-learn 1.9, matplotlib 3.11, voir les notes de version) ;
**la 0.2.0 n'y a pas été re-testée**. Précautions prises : chemins `pathlib`, aucun `:` dans les noms de fichiers, connexions SQLite refermées
(contrôlé par des tests sous Linux), écritures atomiques par `os.replace`.

## Correspondance avec l'architecture attendue

| Étape de l'architecture cible | Module | Remarque |
|---|---|---|
| Données de marché | `data_pipeline.py` (+ `data.py`, `markets.py`) | magasin **incrémental** ; révisions du fournisseur signalées ; barres non terminées écartées |
| Préparation des données | `data_pipeline.py`, `feature_engineering.py` (+ `features.py`) | une seule définition des variables et des étiquettes pour les trois environnements |
| Entraînement | `train.py` | apprentissage **par lots** ; optimisation chronologique interne ; purge des étiquettes inconnues |
| Validation | `evaluate.py`, `backtest.py`, `stats.py` | mêmes critères que la recherche + qualité des prédictions + comparaison au champion |
| Sélection et sauvegarde | `model_registry.py` | version, paramètres, résultats, date d'entraînement ; un seul champion par famille |
| Moteur de prédiction | `predict.py` | nouvelles données → champion → probabilités → enregistrement avant le résultat |
| Monitoring et suivi | `monitor.py` | rapprochement prédictions/réalité, erreurs, dégradation (CUSUM), dérive des variables |
| Réentraînement périodique | `retrain.py` | nouvelle version → même validation → remplacement seulement si elle est meilleure |
| Trois environnements indépendants | `lab.py` | recherche, validation, prédiction : stockages séparés, prédiction en lecture seule |
| Backtest | `backtest.py` | complété (métriques de probabilités) ; comportement inchangé |

Les noms sont ceux proposés dans ta feuille de route. `data.py`, `features.py`, `models.py`, `pipeline.py` et `registry.py` (le moteur de recherche de la
Phase 8) sont conservés : le cycle de vie les réutilise sans les dupliquer.

**Apprentissage en ligne : non implémenté, volontairement.** La feuille de route recommande de commencer par le *batch* ; c'est ce qui rend chaque
version reproductible, comparable et remplaçable seulement après validation.

### Comment savoir que le système est terminé ? (tes neuf critères)

| Critère | Réalisation | Vérifié par |
|---|---|---|
| Il récupère de nouvelles données | `DataStore.update` : ajoute les barres nouvelles, détecte les révisions du passé | `test_data_store_is_incremental_…` (actions, futures, crypto) |
| Il apprend à partir de données historiques | `train_model` : coupure explicite, étiquettes connues seulement | `test_training_never_sees_the_future_…` |
| Il sauvegarde les modèles entraînés | `ModelRegistry.register` : artefact + empreinte SHA-256 + métadonnées | `test_model_registry_versions_…` |
| Il évalue sur des données indépendantes | fenêtre postérieure à la coupure d'entraînement, modèle figé | `test_cycle_promotes_real_effect_…` |
| Il compare plusieurs modèles et des références simples | `evaluate_models` : logit, gbm, passif, règle simple, liquidités | idem |
| Il prédit sur de nouvelles observations | `PredictionEngine.predict` | `test_prediction_engine_is_readonly_idempotent_…` |
| Il conserve les prédictions pour mesurer leur exactitude | registre chaîné par hachage ; `reconcile` inscrit l'issue sans modifier la prédiction | `test_reconcile_waits_for_outcomes_…` |
| Il détecte une dégradation | CUSUM calibrée, test de dégradation, dérive des variables | `test_cusum_controls_…`, `test_degradation_test_and_feature_drift` |
| Il réentraîne et vérifie que la nouvelle version est meilleure | `run_cycle` : porte de validation + test apparié contre le champion | `test_champion_is_kept_when_the_effect_disappears_…` |

Ta précision — *le réentraînement ne remplace pas automatiquement le meilleur modèle existant* — est testée : un candidat qui ne franchit pas tous les
critères ne remplace jamais le champion, et une mutation du code qui supprimerait cette garde est détectée (voir « Vérification des tests eux-mêmes »).

## Le cycle de vie

```
  données brutes ──► magasin incrémental ──► variables + étiquettes (une seule définition)
                                                    │
        ┌──────────── ENVIRONNEMENT DE VALIDATION ──┴───────────────────────────────────┐
        │  échéance (semestrielle, ou alerte du suivi, au plus 1 fois par trimestre)       │
        │  → entraînement des candidats sur le passé  [jamais sur la fenêtre de validation]│
        │  → validation de TOUS les candidats ET re-validation du champion, même fenêtre   │
        │  → promotion seulement si tous les critères passent, dont « bat le champion »    │
        └───────────────────────────────┬──────────────────────────────────────────────────┘
                              registre de modèles (versions, un seul champion)
                                          │  lecture seule
        ┌──────────── ENVIRONNEMENT DE PRÉDICTION ─┴────────────────────────────────────┐
        │  nouvelles données → champion → P(hausse), rendement espéré, position            │
        │  → enregistré AVANT le résultat → résultat rapproché plus tard → erreurs, CUSUM, │
        │    dérive des variables → alerte → (retour à l'environnement de validation)      │
        └───────────────────────────────────────────────────────────────────────────────────┘
```

**Ce que le modèle apprend** : la probabilité que le rendement capturable sur l'horizon choisi (1 séance par défaut, exécution à l'ouverture suivante)
soit positif. **De la probabilité à la position**, avec la formule de la feuille de route : `E = p·G − (1−p)·L`, où G et L sont le gain et la perte moyens
estimés à l'entraînement ; on ne prend position que si `|E|` dépasse le coût d'un côté (`E_net = pG − (1−p)L − C`), avec une volatilité visée de 10 % et
sans levier. Le rendement espéré et le seuil de coût figurent dans chaque prédiction enregistrée. Une probabilité proche de 50 % peut donc donner une
position non nulle si la perte moyenne estimée dépasse le gain moyen estimé : c'est l'asymétrie G/L qui décide, pas la seule probabilité.

**La porte de validation** (mêmes seuils que la recherche, fixés avant tout résultat — `ValidationPolicy`) : Sharpe net significatif après correction des essais
multiples, Sharpe déflaté, bat le passif, bat la règle simple (tendance 250 jours), reste positif à coûts ×2, stabilité par sous-périodes ; plus
**AUC > 0,5** hors échantillon (qualité des probabilités) et **bat le champion** s'il est lui-même confirmé. La qualité des prédictions et la qualité de la
stratégie sont deux choses distinctes (un modèle peut classer correctement la direction et perdre de l'argent) : les deux sont mesurées. Le score de Brier
(comparé à la fréquence de hausse glissante connue à l'instant de la décision) et la calibration sont mesurés et conservés comme référence du suivi, sans
être bloquants : avec un signal faible, un gain de Brier ne peut pas être démontré sur une fenêtre de quelques années.

**Décisions possibles d'un cycle** : `promoted` · `kept_confirmed` (aucun candidat valide, le champion repasse la validation) · `kept_unconfirmed` (aucun
candidat valide ET le champion échoue : il est conservé mais **non confirmé**) · `no_champion` · `skipped`. Un champion non confirmé continue de produire ses
probabilités (le suivi peut ainsi voir s'il se rétablit) mais sa **position est forcée à plat** (`PredictionEngine(flat_when_unconfirmed=True)`, modifiable) ;
la position qu'il aurait prise reste enregistrée (`position_model`). Chaque cycle est **pré-enregistré** (spécifications, fenêtres, seuils, empreinte) dans le
journal avant tout résultat, et chaque modèle testé sur une fenêtre compte comme un essai de plus pour le Sharpe déflaté.

### Trois environnements indépendants — ce que cela veut dire ici

```
espace_de_travail/
  donnees/       magasin de données brutes (CSV) + vintages.jsonl
  recherche/     experiences.sqlite                              ← étude de la Phase 8 (QuantLab.research)
  validation/    modeles/registry.sqlite + modeles/artifacts/…   ← SEUL environnement qui entraîne
  prediction/    predictions.sqlite (registre chaîné)            ← SEUL environnement qui prédit
```

* **Stockages séparés** : la recherche ne crée ni modèle ni prédiction (testé).
* **La prédiction ne peut rien modifier** : elle ouvre le registre de modèles en **lecture seule** (SQLite `mode=ro` ; le moteur refuse un registre en écriture)
  et n'importe **aucun** code d'entraînement, de réentraînement ni de recherche (un test analyse les imports de `predict.py` et `monitor.py`).
* **Ce qui est validé est ce qui est utilisé** : la validation appelle `predict.score_frame`, le chemin exact de la production.
* **Limite assumée** : ce sont des modules et des bases séparés d'un même paquet Python, **pas des services déployés séparément**.

### Utilisation

```python
from mmlab.data import CSVConnector
from mmlab.lab import QuantLab

with QuantLab("mon_laboratoire", CSVConnector("mes_csv")) as lab:
    lab.update_data("equity", "MON_ETF")           # nouvelles barres (terminées seulement)
    lab.build("equity", "MON_ETF")                 # entraînement + validation + décision (si échéance)
    résultat = lab.daily("equity", "MON_ETF")      # la boucle quotidienne : données → suivi → cycle si échéance → prédiction
    lab.monitor("equity", "MON_ETF")               # rapprochement + bilan de santé
```

`python examples/cycle_csv.py` le fait sur un fichier CSV qui s'allonge d'une séance à chaque « jour ». Au quotidien, il suffit de lancer `lab.daily(...)` une
fois par jour (tâche planifiée) : le laboratoire n'a pas de planificateur intégré.

## Ce que montrent les démonstrations (données synthétiques)

`python -m mmlab lifecycle` rejoue trois actifs jour après jour, en **temps simulé** (les données n'arrivent que jusqu'à la date simulée) :

| Actif | Vérité (connue, car fabriquée) | Résultat observé (mode complet, graine 7) |
|---|---|---|
| `CRYPTO_REGIME` | tendance **forte et rapide** jusqu'au 2022-06-30, aucune après | 2 192 prédictions ; promu 3 fois (2019-12-31, 2020-06-30, 2022-04-20) ; champion **non confirmé** à partir du 2023-04-05 (~9 mois après la fin de l'effet) ; CUSUM franchie en janvier 2024 (~18 mois après) ; position à plat depuis avril 2023 ; Sharpe net 4,15 (IC 95 % 2,84 à 5,47) sur toute la période, mois à plat compris |
| `CRYPTO_NULL` | aucun effet | **0 prédiction** : 13 cycles, aucun modèle ne franchit la validation |
| `EQ_ETF` | aucun effet (autre marché : jours ouvrés, dividendes) | **0 prédiction** : 13 cycles, aucun modèle ne franchit la validation |

Les artefacts altérés (un octet modifié) et les prédictions modifiées après coup sont détectés. Le rapport `rapport_cycle.html` donne, par actif, la décision
de chaque cycle (candidats, critères échoués, re-validation du champion), les courbes et le suivi.

**À lire avant d'interpréter ces chiffres.**

* L'effet injecté est **volontairement fort** pour que la promotion soit observable ; ce n'est pas une estimation de ce que ferait le système sur de vrais
  marchés, où les effets sont faibles. C'est **un seul tirage** : sa performance ne se généralise pas.
* **Le scénario a été choisi après un premier essai décevant.** Avec une tendance plus lente (demi-vie 60 barres), la première démonstration n'a produit
  aucune promotion en 22 cycles : les candidats échouaient surtout à « bat la règle simple » et « bat le passif ». Ce n'était pas un défaut du code (dans un
  cycle examiné à part, un Sharpe de +4,8 contre +4,3 pour la règle de tendance n'était pas significativement meilleur) mais un tirage défavorable. J'ai alors retenu une tendance plus
  rapide, dont la puissance mesurée est plus élevée (79 % contre 62 %, tableau suivant).
* Dans la même exécution, l'effet de la **règle « à plat si non confirmé »** est visible (drawdown limité après la fin de l'effet), mais sur un seul tirage
  cela ne prouve pas qu'elle améliore la performance en général.

### Calibration Monte-Carlo de la porte de validation (`examples/calibration_cycle.py`)

Un tirage = un monde simulé différent ; premier cycle (aucun champion antérieur) ; 500 rééchantillonnages bootstrap ; 2 ans de validation sauf mention contraire.

| Situation | Résultat |
|---|---|
| Aucun effet, **1 cycle**, 40 mondes | **0 fausse promotion** sur 40 |
| Aucun effet, **6 cycles consécutifs** (espacés de 183 barres), 20 mondes = 120 cycles | **1 fausse promotion** sur 120 cycles, dans 1 monde sur 20 |
| Effet fort et rapide (demi-vie 20), 24 mondes | promu dans **79 %** des cas (2 ans de validation) ; **96 %** (3 ans) |
| Effet fort et lent (demi-vie 60), 24 mondes | promu dans **62 %** (2 ans) ; **83 %** (3 ans) |
| Effet moyen et rapide (intensité 0,35), 24 mondes | promu dans **54 %** (2 ans) |

Ce qu'il faut en retenir : la porte est **conservatrice** (elle préfère manquer un effet réel que promouvoir du bruit) mais **pas infaillible** : une fausse promotion a
été observée. Les effectifs sont petits (1 sur 120 cycles, soit environ 0,8 % par cycle, avec un intervalle très large) ; la probabilité de fausse promotion **se
cumule d'un cycle à l'autre** (tests séquentiels). Ce qui la contrôle en exploitation, c'est la re-validation périodique et le suivi des prédictions réelles, pas la
porte seule. Une validation plus longue augmente la puissance, mais le modèle déployé n'a alors pas vu les années les plus récentes (`RetrainPolicy.val_years`,
2 par défaut) : c'est un arbitrage à faire consciemment.

## Le suivi : ce qu'il détecte, et ce qu'il ne détecte pas

| Mécanisme | Ce qu'il détecte | Niveau de fausse alerte mesuré |
|---|---|---|
| **CUSUM** sur l'écart de perte (modèle − fréquence de hausse glissante connue) | une perte durable du gain mesuré en validation | calibré par rééchantillonnage : 5 % sur 250 observations (contrôlé par un test) |
| **Test de dégradation** | le modèle fait *significativement plus* d'erreur que la référence naïve récemment | seuil unilatéral à 5 % |
| **Dérive des variables** (PSI contre les fenêtres de l'entraînement, correction du taux de fausses découvertes) | un changement de la **distribution** des variables | dérive « large » (≥ 1/3 des variables) dans 0,6 % (crypto sans effet), 0,0 % (actions) et **5,6 %** (crypto avec tendance permanente) des contrôles ; « au moins une variable » : 17 à 35 % — c'est pourquoi seule la dérive large déclenche une alerte |
| **Re-validation périodique** du champion | l'échec aux mêmes critères que la promotion | celui de la porte de validation |

Limites à connaître :

* **Le signal faible ne se dégrade pas de façon détectable en quelques semaines.** Dans la démonstration complète, la CUSUM ne franchit son seuil qu'environ 18 mois
  après la fin de l'effet ; la re-validation périodique l'a vu environ 9 mois après. L'absence d'alerte n'est **pas** une preuve que le modèle fonctionne encore.
* **Dérive des variables ≠ changement de relation.** La disparition de la tendance modifie le lien entre variables et rendement, pas leur distribution : le
  détecteur de dérive ne la voit pas. Ce sont deux phénomènes distincts.
* **La fenêtre de validation ne voit pas un changement de régime survenu dans les derniers mois** : un modèle peut être promu juste après la fin d'un effet.
* Le gain mesuré en validation est surestimé par la sélection (« malédiction du gagnant ») : la CUSUM suppose que la moitié seulement est réelle (`skill_shrink`).
* Les taux de fausse alerte de dérive ont été mesurés sur 6 mondes simulés par situation (contrôles successifs fortement dépendants) : ordres de grandeur, pas estimations précises.

## Vérification des tests eux-mêmes

Un test qui passe ne prouve pas qu'il détecte quoi que ce soit. `python tests/mutation_check.py` (~30 s) introduit **12 défauts volontaires** dans une copie du code (fuite
du futur à l'entraînement, référence qui regarde un résultat inconnu, décision qui anticipe la barre suivante, promotion sans archivage de l'ancien champion,
rapprochement d'une issue pas encore connue, prédiction dupliquée, champion remplacé sans validation, artefact chargé sans vérifier l'empreinte, moteur de prédiction
important l'entraînement, seuil CUSUM non calibré, champion non confirmé qui garde sa position, « aucun champion » traité comme une alerte) et vérifie que les tests
échouent. Sur la version livrée : **12 détectés sur 12**. Cela ne prouve pas l'absence d'autres défauts.

## Décisions que je n'ai pas prises à ta place

* **Position à plat si le champion n'est pas confirmé** (par défaut oui ; `flat_when_unconfirmed=False` pour seulement signaler).
* **Durée de validation** (2 ans) et **fréquence des cycles** (semestrielle, alerte au plus trimestrielle) : voir l'arbitrage ci-dessus.
* **Horizon de prédiction** : 1 séance (l'hypothèse de ta feuille de route). Sur ce simulateur, à horizon plus long, des variables de volatilité prédisent le *signe* du
  rendement (effet de convexité : la dérive logarithmique est plus faible en régime de stress) sans qu'aucun avantage de *rendement* n'en découle : c'est la
  distinction entre qualité des prédictions et qualité de la stratégie.
* **Seuils de la porte et du suivi** : fixés avant les résultats (`ValidationPolicy`, `MonitorPolicy`, `RetrainPolicy`) ; les calibrer sur de vraies données est un travail explicite.
  Deux exceptions à signaler : le critère de qualité des prédictions est passé de « Brier relatif > 0 » à « AUC > 0,5 » après qu'un premier essai a donné un Brier négatif malgré un AUC
  supérieur à 0,5, et qu'un calcul de puissance a indiqué qu'avec un signal faible un gain de Brier ne peut pas être démontré sur quelques années ; et le plancher de dérive PSI a été fixé à 0,25 (seuil conventionnel de « changement majeur ») après mesure des fausses alertes à 0,10.

## Sécurité des artefacts

Les modèles sont sauvegardés avec `joblib` (pickle). L'empreinte SHA-256 protège contre l'altération d'un fichier ; elle ne protège pas contre un registre malveillant.
**Ne chargez jamais un artefact qui ne provient pas de votre propre registre.** Les prédictions sont chaînées par hachage, localement : une preuve opposable suppose un
ancrage externe de l'empreinte.

## Ce qui n'est pas couvert

Données quotidiennes uniquement ; données réelles non testées (tout ce qui précède est sur des données synthétiques) ; pas d'exécution d'ordres ni de connexion à un
courtier ; pas d'apprentissage en ligne ; pas de planificateur intégré ; un cycle de vie **par actif** (pas de gestion d'un portefeuille de modèles) ; `service.py`
n'expose pas encore le cycle de vie ; pas de test sous Windows pour la 0.2.0 ; pas d'impact de marché, de capacité ni de microstructure.

---

# Environnement de recherche (Phase 8)

Le moteur de recherche d'origine, inchangé : le protocole de validation du parcours (Phases 5 à 7) appliqué à l'identique à tous les marchés.

## Ce que fait la démonstration de recherche (`python -m mmlab demo`)

1. Génère 4 marchés **sans aucun avantage exploitable** (contrôles négatifs) + 1 marché avec une **tendance injectée**
   (contrôle positif), partageant un facteur de risque et des régimes de stress communs.
2. Normalise chaque marché avec ses propres règles, contrôle la qualité des données et audite les fuites d'information.
3. Évalue 4 modèles (tendance, retour à la moyenne, régression ridge, gradient boosting) et 3 références (passif, règle simple, liquidités)
   en validation glissante, **net de coûts**, avec un test final chronologique jamais utilisé pour choisir.
4. Corrige la sélection : 20 essais pré-enregistrés, Sharpe déflaté, taux de fausses découvertes.
5. Étudie la volatilité (EWMA, GARCH), les régimes, les corrélations, un modèle factoriel (ACP) et des portefeuilles multi-marchés.
6. Rejoue une stratégie **figée** barre par barre et inscrit chaque signal dans un registre chaîné infalsifiable.

Sur le tirage de référence (graine 7) : 0 faux positif sur 16 essais sans avantage ; effet injecté détecté par 2 stratégies sur 4.
**Ce tirage unique est plus favorable que la moyenne.** La calibration sur 20 univers simulés (`examples/calibration_montecarlo.py`,
~2,5 min, résultats dans `sortie_demo/calibration_montecarlo.json`) donne :

| Mesure (20 univers) | Résultat |
|---|---|
| Essais sans avantage déclarés « démontrés » (protocole) | **0 / 320** |
| Mêmes essais jugés « prometteurs » par des critères naïfs | Sharpe net > 0 : 133 ; Sharpe net > 0,5 : 27 ; IC 95 % au-dessus de 0 : 7 |
| Effet injecté déclaré « démontré » (tendance 60 j / ridge / boosting) | 3 / 20, 3 / 20, 1 / 20 |

Le protocole est donc **conservateur** : il évite les fausses découvertes au prix d'une puissance limitée sur un test final d'environ 4 ans.
Les seuils ont été fixés avant ces mesures et n'ont pas été ajustés après coup ; les calibrer (compromis faux positifs / puissance, verdict à niveaux)
est un travail à mener explicitement.

## Architecture complète

| Module | Rôle |
|---|---|
| `markets.py` | Règles par marché : ajustement dividendes/fractionnements, bid/ask et carry, funding, contrats successifs et roulement, coûts |
| `data.py` | Connecteurs (`CSVConnector`, `SyntheticConnector`), contrôles qualité, nettoyage journalisé, empreinte des données |
| `data_pipeline.py` | **(0.2.0)** Magasin de données incrémental, détection des révisions, barres terminées seulement |
| `features.py` | Variables causales, volatilité EWMA et GARCH(1,1), régimes (mélange gaussien), audit anti-fuite |
| `feature_engineering.py` | **(0.2.0)** Variables, étiquettes et schéma partagés par l'entraînement, la validation et la prédiction |
| `models.py` | Références, régression ridge et gradient boosting en validation glissante avec purge (recherche) |
| `train.py` | **(0.2.0)** Entraînement d'un modèle probabiliste à une date de coupure |
| `backtest.py` | Exécution à la barre suivante (délai ≥ 1 imposé), coûts, transactions, métriques (dont la qualité des probabilités en 0.2.0) |
| `stats.py` | Bootstrap stationnaire, Sharpe probabiliste et déflaté, Benjamini-Hochberg ; AUC et moyennes avec test bootstrap (0.2.0) |
| `evaluate.py` | **(0.2.0)** Porte de validation d'un modèle figé : critères, références, comparaison au champion |
| `model_registry.py` | **(0.2.0)** Versions, artefacts avec empreinte, statuts, un seul champion par famille |
| `predict.py` | **(0.2.0)** Moteur de prédiction (registre en lecture seule), prédictions enregistrées avant leur résultat |
| `monitor.py` | **(0.2.0)** Rapprochement prédictions/réalité, erreurs, CUSUM, dérive des variables, bilan de santé |
| `retrain.py` | **(0.2.0)** Cycle de réentraînement : candidats → validation → décision |
| `lab.py` | **(0.2.0)** Façade : trois environnements, boucle quotidienne |
| `portfolio.py` | Grille commune multi-calendriers, ACP, poids (égaux, inverse volatilité, variance minimale Ledoit-Wolf) |
| `pipeline.py` | Protocole complet par jeu de données + verdict d'étude (8 critères fixés à l'avance) |
| `registry.py` | Journal d'expériences pré-enregistrées ; registre chaîné par hachage (signaux, et en 0.2.0 prédictions et résultats) |
| `paper.py` | Suivi prospectif en simulation (stratégie figée, rejeu barre par barre) |
| `service.py` | Façade JSON → JSON avec droits par formule : point d'entrée d'une future API |
| `demo.py`, `reporting.py`, `lifecycle_demo.py`, `lifecycle_report.py` | Démonstrations et rapports HTML autonomes |

## Brancher ses propres données

`CSVConnector(dossier)` lit `<dossier>/<SYMBOLE>.csv` (colonne `date`, dates sans fuseau supposées en UTC — à vérifier).

| Marché | Colonnes | Traitement |
|---|---|---|
| `equity` | `open, high, low, close, volume` + facultatif `dividend` (montant), `split` (ratio) | prix **bruts** ajustés des dividendes et fractionnements |
| `fx` | `open, high, low, close` + facultatif `spread` (en prix), `carry` (différentiel de taux annuel) | coût = demi-spread variable ; swap sur jours calendaires |
| `crypto` | `open, high, low, close, volume` + facultatif `funding` (par barre) | marché 7j/7 ; funding payé par les positions longues si positif |
| `futures` | une ligne par date **et par contrat** : `contract, expiry, open, high, low, close, volume` | série continue ajustée par ratio ; coût de roulement séparé |

```python
from mmlab.data import CSVConnector
from mmlab.service import ResearchService, Entitlements
svc = ResearchService(CSVConnector("mes_donnees"), registry_path="registre.sqlite")
svc.run_study({"study": "mon-etude", "datasets": [{"market": "equity", "symbol": "SPY"}], "candidates": ["momentum", "ridge"]})
```

**Avant tout usage sur données réelles** : vérifier la licence d'utilisation des données (les sources gratuites n'autorisent généralement pas la redistribution
commerciale), calibrer les coûts du marché (`get_market("fx", swap_markup_bps_annual=...)`), n'alimenter le laboratoire qu'avec des **barres terminées**, et
conserver un jeu de test final intact. Le magasin de données conserve le brut tel que livré : si le fournisseur corrige le passé, c'est signalé
(`on_revision="flag"` par défaut : les données déjà stockées sont conservées pour que les modèles restent reproductibles).

## Conventions importantes

* **Exécution** : décision à la clôture de la barre *t*, ordre exécuté à l'ouverture de *t+1* au plus tôt. `ExecutionModel(delay_bars=0)` est refusé.
* **Aucun levier** : position plafonnée à 1 fois le capital ; volatilité visée 10 % par défaut.
* **Sharpe** : annualisé, rendement sans risque pris nul (performance en excès de liquidités).
* **Sharpe déflaté** : dispersion des Sharpe entre essais estimée par la MAD (robuste à un essai très fort), plancher = variance sous H0. C'est une variante pragmatique de Bailey & López de Prado (2014).
* **Coûts** : hypothèses de démonstration (voir le rapport, section 3), à calibrer sur le courtier réel.
* **Horodatages** : dans le registre chaîné, `ts_utc` est l'heure réelle d'écriture ; en simulation, la date simulée est le champ `asof`.

## Limites connues

Données quotidiennes uniquement ; pas d'impact de marché ni de capacité ; pas de microstructure ; données synthétiques pour les démonstrations ;
le registre chaîné est local (une preuve opposable suppose un ancrage externe de l'empreinte) ; pas d'authentification, de facturation ni d'isolation
entre clients (voir la note de cadrage).

## Notes de version

* **0.2.0** — Cycle de vie complet des modèles : `data_pipeline`, `feature_engineering`, `train`, `evaluate`, `model_registry`, `predict`, `monitor`, `retrain`, `lab`.
  Modifications additives des modules existants (comportement par défaut inchangé, 16 tests d'origine identiques) : `SynthSpec.trend_end` (changement de régime simulé),
  `SyntheticConnector(specs=…)`, prédictions dans le registre chaîné (`record_prediction`, `frame(kind, strategy_id)`), `probability_metrics`, `bootstrap_auc`,
  `bootstrap_mean_pvalue`.
* **0.1.1** — Correctif Windows : `PermissionError [WinError 32]` à la suppression des fichiers temporaires. Cause : `PaperLedger.verify()` retournait au milieu
  d'une lecture et laissait la connexion SQLite ouverte ; Linux tolère la suppression d'un fichier ouvert, pas Windows. Désormais les curseurs sont lus
  en entier, `ExperimentRegistry`, `PaperLedger` et `ResearchService` ont `close()` et s'utilisent avec `with`, `PaperLedger.verify_file(chemin)` vérifie un
  fichier sans garder de connexion, et `run_demo` referme toujours ses registres. Deux tests contrôlent qu'aucun fichier SQLite n'est resté ouvert (contrôle actif sous Linux).
* **0.1.0** — Version initiale.
