# Installer le modèle commun 0.4.0 (sans toucher à l'interface)

Le dossier `mmlab_ui/` (l'interface) **n'est pas modifié**. Seul le dossier `mmlab/` (le modèle) est remplacé.

## 1. Remplacer le modèle

1. Fermer l'application MMLab UI.
2. Dans le dossier `BC` (celui qui contient `mmlab/`, `mmlab_ui/`, `docs/`…) :
   * renommer `mmlab` en **`mmlab_030_ancien`** (retour arrière possible) ;
   * renommer `tests` en **`tests_030_ancien`** (ils testent l'ancien code).
3. Extraire cette archive **à la racine de `BC`** : elle ajoute `mmlab/` (nouveau), `tests_040/`, `docs/MODELE_COMMUN_0.4.0.md`, et remplace `CHANGELOG.md` et `pyproject.toml`.
4. Vérifier, dans un terminal (PowerShell) ouvert dans `BC` :
   ```
   python -m mmlab --version
   ```
   → `mmlab 0.4.0`. L'application n'a rien à reconfigurer : le « dossier du modèle » reste `BC`.

## 2. Vérifier l'environnement (1 minute)

Dans le même terminal, dans le dossier `BC` :
```
python -m mmlab doctor
```
Il affiche **quel Python** est utilisé et l'état de chaque bibliothèque (numpy, pandas, scipy, scikit-learn, joblib). Si une ligne dit `MANQUE` — c'est le cas si scikit-learn n'est pas installé dans le Python 3.13 de votre terminal — installez tout d'un coup **dans ce Python** :
```
python -m pip install -r requirements.txt
```
puis relancez `python -m mmlab doctor` : tout doit être `OK`.

> L'application peut utiliser un **autre** Python que celui de votre terminal (voir ses Réglages ; la commande `py -0p` liste les Python installés). Le modèle a besoin de ses bibliothèques dans le Python que l'application utilise pour lui : l'application propose d'y installer ce qui manque. Les commandes `python -m mmlab …` de ce guide, elles, s'exécutent dans le Python de votre terminal.

## 3. Vérifier sans réseau (2 minutes)

```
python -m mmlab demo --signal 0.0 --assets 24
python -m mmlab demo --signal 0.6 --assets 24
python tests_040/run_tests.py
```
Si une commande répond « Il manque dans ce Python : … », c'est l'étape 2. Le premier doit conclure « avantage non démontré » **en conservant le modèle** et en montrant ses courbes ; le second doit retrouver l'avantage planté et confirmer le modèle. Chaque démonstration repart d'un dossier propre (`sortie_demo`), elles sont indépendantes. Marchés **synthétiques** : c'est la mécanique qui est vérifiée, pas un marché réel. La suite de tests dure de 3 à 8 minutes selon l'ordinateur.

## 4. Repartir d'un espace de travail propre (recommandé)

L'ancien entraînement a laissé un registre et un journal de consultations par marché. Pour que le nouveau modèle commun parte propre (sans la mention « test final déjà consulté » héritée de l'ancien code), renommer :

`%APPDATA%\MMLabUI\models\crypto\workspace`  →  `workspace_030` (dans l'Explorateur de fichiers : collez `%APPDATA%` dans la barre d'adresse)

**Ne pas toucher à `...\crypto\store`** : ce sont vos données déjà téléchargées, le modèle commun les réutilise.

## 5. Constituer l'univers (une fois par classe d'actifs)

> **Dans PowerShell, copiez les commandes telles quelles et remplacez seulement ce qui est expliqué.** N'écrivez jamais de chevrons `<` `>` ni de barres `|` : PowerShell les lit comme des redirections (c'est l'erreur « L'opérateur < est réservé » : un marqueur de mon guide précédent avait été copié tel quel).

**Crypto** — les 100 marchés USDT les plus échangés de Binance (réseau requis, quelques minutes, reprise automatique si interrompu) :
```
python -m mmlab universe --top 100 --store "$env:APPDATA\MMLabUI\models\crypto\store"
```
(Sous l'invite de commandes classique `cmd.exe`, écrire `%APPDATA%` à la place de `$env:APPDATA`. Le programme comprend aussi `%APPDATA%` tel quel, même sous PowerShell.) Le rapport est dans `universe_report.json`, à côté des données.

**Forex** — le programme ne télécharge pas le forex : il faut vos fichiers CSV de cours **quotidiens**, **un fichier par paire** (par exemple `EURUSD.csv`, `GBPUSD.csv`…), tous dans un même dossier. Le nom du fichier devient le nom du marché. Avec des fichiers au format Yahoo (colonnes `Date, Open, High, Low, Close, Adj Close, Volume`) :
```
python -m mmlab data-import-dir --dir "C:\Users\VOTRE_NOM\Documents\forex" --market fx --format yahoo --source "Yahoo Finance" --license "usage personnel" --store "$env:APPDATA\MMLabUI\models\forex\store"
```
À adapter : le dossier après `--dir`, et `--format` (`yahoo`, `stooq`, `fx_bidask` pour des cours achat/vente, ou `generic`). Un fichier de forex sans volume est normal : les variables de volume sont alors écartées. Les conditions d'utilisation de la source de données restent à vérifier de votre côté.

## 6. Entraîner et lire

Dans l'application → profil **Crypto** → onglet **Entraînement** → un marché de l'univers (par exemple Bitcoin) → entraîner. Le modèle commun est entraîné sur **tous** les marchés du dépôt.

* **En direct** : la courbe « AUC des essais » montre d'abord l'apprentissage de la direction palier par palier.
* **Statistiques** : les graphiques de la dernière étude, dont les courbes d'apprentissage (direction, volatilité, selon les données, d'une séance à l'autre).
* **Discuter** / prédire : une probabilité, un rendement attendu et un intervalle sont donnés même si le modèle n'est pas confirmé ; la position simulée reste alors à plat, et le message le dit.

## 7. Campagne d'entraînement permanente et modèle crypto en 4 heures (nouveau)

Un **second modèle crypto**, en bougies de 4 heures, tourne en parallèle du modèle quotidien. Une **campagne** va chercher les marchés et entraîne ; on peut la mettre en pause, éteindre l'ordinateur, puis relancer **la même commande** : elle reprend là où elle s'est arrêtée.

Double-clic sur `scripts_campagne\campagne_crypto_4h.bat`, ou dans PowerShell, dans `BC` :
```
python -m mmlab campaign run --profile crypto4h --top 300
```
Pause : Ctrl+C (une fois). Reprise : relancer. État : `python -m mmlab campaign status --profile crypto4h`. Guide complet : `docs\CAMPAGNE_ET_MODELE_4H.md`.

## Retour arrière

Fermer l'application ; supprimer `mmlab` ; renommer `mmlab_030_ancien` en `mmlab` (et `tests_030_ancien` en `tests`) ; remettre `workspace_030` en `workspace` si besoin.
