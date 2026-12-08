# Journal des modifications

## 0.4.0 — modèle commun par classe d'actifs (refonte du code du modèle ; l'interface n'est pas modifiée)

*Révision 5 : **second modèle crypto en bougies de 4 heures** (`crypto4h`) en parallèle du quotidien — marché, qualité des données (une durée de barre fausse est refusée), variables intrajournalières (heure de la journée, 20 et 40 jours), fenêtres et blocs de rééchantillonnage convertis en barres ; **campagne d'entraînement reprenable** (`python -m mmlab campaign run|status|pause|reset`) : état atomique après chaque marché, pause propre, reprise après extinction, verrou à signe de vie, séances intermédiaires qui ne consultent pas la fenêtre finale et ne comptent pas d'essais, séance finale unique, extension de l'univers, source « dossier de fichiers » pour le forex ; `universe`, `predict`, `status` acceptent la durée de barre et `--profile` ; `predict --refresh` ; lanceurs `scripts_campagne\*.bat` ; plafond de mémoire et rééchantillonnage allégé pour les très grands panels.*

*Révision 4 : **forex sans volume** (fichiers Yahoo/Stooq) : les variables vides sont écartées au lieu de faire échouer la construction des arbres ; **rapports et pont** : quand l'entraînement est impossible (pas assez de données), un rapport explicatif est produit au lieu d'une erreur ; **chemins** : `%APPDATA%` est développé par le programme (PowerShell ne le fait pas) ; messages clairs quand un marché, un dépôt ou un espace de travail est introuvable ; guide d'installation sans chevrons ni marqueurs à copier.*

*Révision 3 : commande `doctor` (quel Python, quelles bibliothèques) ; une bibliothèque manquante donne un message clair en français au lieu d'une pile d'erreurs, aussi pour `tests_040/run_tests.py` ; `--version` et `doctor` répondent même sans pandas ni scikit-learn.*

*Révision 2 : `demo` repart d'un dossier propre à chaque exécution (deux démonstrations successives dans le même dossier additionnaient leurs essais dans le registre : la seconde ne pouvait plus être confirmée) ; l'explication distingue « avantage détecté mais critère(s) non satisfait(s) » de « aucun avantage détecté ».*

**Un seul modèle « crypto » entraîné sur tous les marchés crypto du dépôt** (cent ou plus), puis le même procédé pour le forex et les ETF. Les actions sont repoussées.

* **Le modèle existe toujours.** « Aucun avantage démontré » ne signifie plus « rien n'est conservé » : le modèle appris reste le modèle courant, **non confirmé** (probabilités calibrées données pour information, position simulée à plat). Le protocole décide seulement s'il est *confirmé*.
* **Courbes d'apprentissage toujours produites** : perte d'entraînement et de validation par palier de rounds, R² de la volatilité, compétence selon la quantité de données, trajectoire d'une séance à l'autre. Le journal des essais (lu en direct par l'interface) reçoit la courbe de direction palier par palier.
* **Trois têtes** : direction (régression logistique et arbres peu profonds, calibrées) et **volatilité** (la compétence presque toujours apprenable, qui fixe l'échelle de l'intervalle 5–95 % et la taille du risque). Variables normalisées par la volatilité de chaque marché : un même modèle sert tous les marchés.
* **Fenêtres communes à tous les marchés** (mêmes dates de coupure, purge), **observations = dates** : toutes les incertitudes par blocs de dates (60 mondes sans avantage : 3 faux positifs avec les dates, 14 avec un test par lignes).
* **Audit des données** : un marché n'a plus besoin de ~2 200 barres à lui seul ; 160 suffisent pour participer au modèle commun (le panel apporte la puissance statistique).
* **Séance identique reprise sans réapprentissage** ni nouvelle consultation du test final ; **modèle confirmé jamais remplacé à la légère** ; marché jamais vu à l'entraînement jamais « confirmé ».
* **Nouveautés en ligne de commande** : `universe` (les N marchés USDT les plus échangés de Binance), `data-import-dir`, `study` (modèle commun), `predict`, `status`, `demo` (marchés synthétiques). Les commandes `mc`, `mc-report`, `lifecycle` de la 0.3.0 ne sont pas reprises.
* **Compatibilité** : le pont de l'interface (`mmlab_bridge.py`) et les extracteurs de rapports de l'interface fonctionnent **sans modification** ; l'API Python utilisée par le pont est conservée.
* **Tests** : 121 tests (anti-fuite, fenêtres, apprentissage avec et sans signal, statistiques, séances, prédiction, univers, bougies de 4 heures, campagne reprenable, contrat avec l'interface). Les anciens tests de la 0.3.0 portent sur l'ancien code : les conserver à part (`tests_030_ancien`).
* **Limites connues** : tests faits sur des marchés synthétiques (pas de réseau pendant le développement) ; le téléchargement `universe` n'a été éprouvé que contre une API simulée ; biais du survivant dans l'univers « les plus échangés aujourd'hui ».
* Un test de l'interface (`test_4_training_then_prediction_in_both_modes`) suppose qu'un **seul** marché suffit à obtenir `PROMOTE` : ce n'est plus vrai par conception (il faut au moins 5 marchés pour confirmer un modèle commun). Le reste de la suite de l'interface passe.

## 0.3.0 — protocole de validation scientifique (réponse au cahier des charges correctif)

**Lot 1 — audit et reproductibilité.** Code source, tests et journaux fournis ; formules vérifiées par simulation indépendante ; Sharpe déflaté publié + variante 0.2.0 comparés (la plus exigeante retenue) ; libellés AUC/calibration corrigés (`docs/STATISTICS.md`) ; PBO, taille d'échantillon effective, effets minimaux détectables, intervalles exacts ; simulations Monte-Carlo sur 2 280 mondes à graines consécutives, sans sélection.
**Lot 2 — données réelles (outillage).** `real_data/` : analyseurs (Yahoo, Stooq, Binance, FX bid/ask, contrats à terme, générique), SHA-256 des fichiers bruts, manifeste et vérification de reconstruction, disponibilité point-in-time, séries révisées, univers et biais de survie, audit de données. **Aucune donnée réelle n'a été importée** (pas d'accès réseau ; aucune donnée inventée).
**Lot 3 — validation scientifique.** Contrat de prédiction haché ; walk-forward purgé avec embargo ; réglage imbriqué ; journal des essais ; test final verrouillé ; correction des tests répétés ; sonde de causalité ; douze critères ; décision à quatre statuts tenant compte de la puissance.
**Lot 4 — modèles et pondérations.** Calibration sur fenêtre distincte ; distribution des rendements (mixture, quantiles) ; empilement hors pli ; importance et stabilité des variables ; trois systèmes de poids distincts.
**Lot 5 — portefeuille et suivi.** `portfolio_simulator` (simulation jointe, covariance du passé seul, plafonds, bande de non-négociation, coûts de rebalancement) ; scénarios de coûts ; dérive de relation, dégradation du rendement net, capacité d'exécution ; réconciliation distinguant « en attente » et « manquant » ; tableau de santé ; schéma de prédiction étendu.
**Intégration.** `cycle_v3` : le protocole décide, le registre exécute ; journal du protocole persistant. `cli030` : `data-import`, `data-verify`, `data-audit`, `study`, `mc`, `mc-report`. Rapports : audit, apprentissage, validation (+ `validation_summary.json`), prédictions, suivi, simulation.

**Tests** : 33 → 102 ; **mutations** : 12 → 37 (toutes détectées). Le cycle de vie 0.2.0 reste présent pour les artefacts de schéma 1.

### Défauts de mes propres travaux découverts et corrigés pendant le développement
- Le scénario « inversion de signe » ne renversait pas la relation (une dérive AR(1) de signe inversé reste exploitable) : remplacé par un retour à la moyenne ; sans cela, un modèle était promu à tort dans ce scénario.
- Les « révisions de données » de la simulation rendaient les barres incohérentes (anomalie bloquante, scénario trivial) : révision cohérente de la barre entière.
- Les scénarios de suivi étaient étiquetés « fausse promotion » alors que l'effet existe pendant la validation : étiquette corrigée.
- Détecteurs de suivi essayés puis **retirés** faute de gain démontré : banque de CUSUM à plusieurs échelles, CUSUM sur les rendements nets.
- Plusieurs tests mal calibrés corrigés (pente de calibration trop bruitée sur un seul tirage ; borne de dérive de relation ; hypothèse d'index en nanosecondes sous pandas 3 ; etc.).

### Non fait / non démontré
Données réelles (critère n° 1) ; intégration continue sur un service externe (journaux locaux seulement) ; simulation du protocole avec gradient boosting et sur plusieurs actifs corrélés ; extension multi-marchés (Lot 6) ; données intrajournalières.
