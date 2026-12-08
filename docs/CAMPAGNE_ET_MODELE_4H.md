# Campagne d'entraînement permanente et modèle crypto en 4 heures

## En bref

* **Deux modèles crypto en parallèle.** `crypto` (bougies quotidiennes, celui de l'interface) et `crypto4h` (bougies de 4 heures). Chacun a son dépôt de données, son espace de travail, son modèle. Ils ne se mélangent jamais : le programme **refuse** d'importer des bougies quotidiennes dans le modèle 4 heures et inversement (anomalie « frequence_incorrecte »).
* **Une campagne = une commande** qui va chercher les marchés, les importe, entraîne le modèle commun, et peut être **mise en pause, interrompue, ou l'ordinateur éteint** : la même commande relancée reprend là où elle s'était arrêtée, sans rien retélécharger.
* Fonctionne pour toutes les classes : `--profile crypto4h`, `--profile crypto` (alimente le profil Crypto de l'interface), et, avec des fichiers CSV, le forex ou les ETF.

## Lancer

**Double-clic** sur `scripts_campagne\campagne_crypto_4h.bat`, ou dans PowerShell, dans le dossier `BC` :

```
python -m mmlab campaign run --profile crypto4h --top 300
```

Rien d'autre à saisir. La même commande sert à **lancer** et à **reprendre**. On voit défiler les marchés, avec une estimation du temps restant :

```
Nouvelle campagne « crypto4h » : marché crypto4h, bougies de 4h
312 marché(s) cible(s) retenus (liste figée dans l'état : une reprise parle du même univers)
[1/312] BTCUSDT … 
       13 128 barres
[2/312] ETHUSDT … reste ≈ 9 min
...
Séance intermédiaire : 100 marchés, protocole allégé
   → INSUFFICIENT_EVIDENCE · volatilité R² 0.31 · direction AUC hors pli 0.503 · 74.2 s
```

Options utiles : `--top N` (nombre de marchés), `--train-every N` (une séance intermédiaire tous les N marchés, 0 = aucune), `--final-bars N` (test final **en jours**), `--no-final` (collecter et apprendre sans jamais ouvrir la fenêtre finale), `--symbols BTCUSDT,ETHUSDT` (liste explicite), `--quotes USDT,USDC`.

## Pause, extinction, reprise

| Ce que vous faites | Ce qui se passe | Reprise |
|---|---|---|
| **Ctrl+C une fois** | l'étape en cours se termine proprement (le marché en train d'être importé, ou la séance est abandonnée proprement), puis « Pause enregistrée » | la même commande |
| `pause_campagne_4h.bat` depuis une autre fenêtre | idem | la même commande |
| Ctrl+C deux fois, fermer la fenêtre, éteindre l'ordinateur, coupure de courant | arrêt immédiat ; tout est conservé **jusqu'au dernier marché terminé** (l'état est enregistré de façon atomique après chaque marché, avec une copie de sécurité) | la même commande |

**Ce qui n'est pas repris à mi-chemin :** une séance d'entraînement *en cours* (de quelques secondes à quelques minutes) est refaite en entier à la reprise ; un marché en cours de téléchargement est retéléchargé. Rien d'autre n'est refait.

Une campagne en cours place un verrou. Si elle s'arrête brutalement, le verrou est jugé abandonné après 90 secondes ; si la reprise répond « une campagne semble déjà en cours », attendez une minute ou ajoutez `--force`.

`python -m mmlab campaign status --profile crypto4h` (ou `etat_campagne_4h.bat`) dit où elle en est : marchés importés, en attente, en échec, trop courts, séances faites avec leurs courbes (volatilité R², direction AUC hors pli).

## Comment se déroule l'apprentissage

1. **Collecte.** Chaque marché est téléchargé puis importé par la procédure habituelle (copie du fichier brut sous son empreinte, manifeste, audit). Un marché trop court ou défectueux est mis de côté et signalé, sans arrêter la campagne.
2. **Séances intermédiaires** (tous les `--train-every` marchés) : le modèle apprend et se mesure hors échantillon, vous gardez la **courbe d'apprentissage d'une séance à l'autre** (le panel grandit). Elles **ne consultent jamais la fenêtre finale** et **ne comptent pas d'essais** : elles n'entament pas la rigueur statistique.
3. **Séance finale** : quand plus rien n'est en attente, une seule séance au protocole complet, la seule qui puisse ouvrir la fenêtre finale verrouillée (une consultation, journalisée).

> **Attention :** chaque nouvelle séance finale (après `--top` plus grand, ou `--refresh` avec de nouvelles données) est un **nouveau regard** sur une fenêtre finale qui recouvre la précédente : il est compté et durcit les critères. Relancer des séances finales « pour voir » est exactement ce que le protocole cherche à décourager. Pour apprendre sans y toucher : `--no-final`. Le modèle est alors conservé, non confirmé.

## Le modèle 4 heures : ce qui change

* **Six fois plus de lignes par marché** : des courbes d'apprentissage plus riches, une volatilité mieux apprise.
* **Variables en plus** : heure de la journée (saisonnalité intrajournalière) et mouvements sur 20 et 40 jours.
* **Les seuils « en jours » sont convertis en barres** : test final de 500 jours = 3 000 barres (plafonné à 30 % de l'histoire commune), blocs de rééchantillonnage de 10 jours = 60 barres, échauffement des variables de 240 barres.
* **Les coûts pèsent six fois plus souvent.** Les frais, le demi-écart et le glissement (8 points de base par côté, hypothèse du modèle) sont ceux d'*une* transaction ; à 4 heures on peut en faire jusqu'à six fois plus. L'avantage nécessaire pour les couvrir est donc nettement plus difficile à atteindre qu'à 24 heures.

**Attentes honnêtes.** Plus de lignes ne veut pas dire plus de signal : les marchés cryptos bougent ensemble, et les lignes d'un même moment sont très corrélées. Attendez-vous à une **volatilité bien apprise**, à une direction proche du hasard, et très probablement à **aucun avantage démontré net de coûts**. Une AUC de direction hors pli au-dessus de 0,55 serait suspecte (chercher une fuite ou un biais d'abord).

## Combien de marchés

* **70 à 300 marchés** : le cas visé. Mesuré sur une machine à un seul cœur avec des marchés *synthétiques* : 70 marchés × 3 600 barres de 4 heures (237 000 observations), séance complète en environ 2 minutes, 0,5 Go de mémoire. Au-delà, comptez plus long et ≈ 2 Go pour 300 marchés. Un plafond de 3 millions d'observations écarte, au-delà, les barres les plus anciennes de chaque marché ; les calculs d'incertitude travaillent sur un sous-ensemble au-delà de 200 000 lignes.
* **1 000 ou 2 000 marchés** : Binance ne liste pas autant de cryptos *distinctes* (de l'ordre de quelques centaines, la commande affiche le nombre réel). Ajouter des monnaies de cotation (`--quotes USDT,USDC`) n'ajoute que des doublons de la même crypto (écartés par défaut) ; les paires cotées en BTC ou en ETH sont des prix *relatifs*. Pour aller plus loin il faut d'autres plateformes, par fichiers CSV (`--source folder`). Et au-delà de quelques centaines de cryptos très corrélées, le gain d'information est faible : le nombre de marchés *réellement indépendants* plafonne.
* **Biais du survivant** : « les plus échangés aujourd'hui » ne contient que des survivants. Les rapports le rappellent.

## Après la campagne

```
python -m mmlab predict --profile crypto4h --symbol BTCUSDT --refresh
python -m mmlab status  --profile crypto4h
python -m mmlab campaign run --profile crypto4h --refresh --retry-failed     # mettre les données à jour puis reprendre
```
`--refresh` (réseau) télécharge d'abord les dernières bougies de CE marché. Un modèle non confirmé donne quand même sa probabilité calibrée, son rendement attendu et son intervalle ; la position simulée reste à plat.

**Où sont les fichiers :** `%APPDATA%\MMLabUI\models\crypto4h\` — `store\` (données), `workspace\` (registre de modèles, journal des essais, `studies\<marché>\validation_report.html`), `campaign\` (état, journal `campaign.log`).

## Pour d'autres classes d'actifs

```
python -m mmlab campaign run --profile forex --market fx --source folder --folder "C:\Users\VOTRE_NOM\Documents\forex" --format yahoo
```
Même principe : un fichier CSV quotidien par paire, la campagne importe, entraîne, et reprend si elle est interrompue.

## Interface

Le profil 4 heures **n'apparaît pas dans l'interface** : elle ne sait télécharger que des bougies quotidiennes (le profil Crypto quotidien, lui, peut être alimenté par `--profile crypto`). L'afficher avec ses écrans (Entraînement, Prédire, Statistiques) demande une modification de l'interface (téléchargement par durée de barre), à faire sur demande. En attendant, tout se pilote par la campagne et la ligne de commande.

## Ce qui n'a pas pu être vérifié

* Le téléchargement réel depuis Binance (testé contre un serveur **simulé**, pagination et mise à l'écart de la bougie en cours comprises).
* Windows et Python 3.13 (développé et testé sous Linux, Python 3.12).
* Les durées sur votre machine (les mesures ci-dessus viennent d'un seul cœur, avec des données synthétiques).
