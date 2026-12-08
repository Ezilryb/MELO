# MMLab Interface

Logiciel de bureau (Windows 11) qui pilote le modèle **MMLab 0.3.0** : on tape « Bitcoin », le logiciel télécharge le marché sur Binance,
l'importe et l'audite, interroge le modèle, puis affiche la réponse (relue par Mistral ou non selon le mode).
**Le code du modèle n'est jamais modifié** : l'interface appelle son API Python dans un processus caché (aucune console visible).

## Installation (Windows 11)

1. Dépose le dossier `mmlab_ui` **dans le dossier du modèle** (à côté de `mmlab/`). Il le détectera tout seul.
   Ailleurs ? Paramètres → « Dossier du modèle » (celui qui contient `mmlab`).
2. Dans un Python 3.12 : `pip install PySide6 keyring`
3. Double-clique sur **`LANCER_MMLab.pyw`** (pas de console).
3b. **Le Python qui lance le logiciel n'est pas forcément celui du modèle.** Au démarrage, le logiciel vérifie que le modèle démarre vraiment (pastille en haut à droite : « Modèle prêt » ou « Modèle indisponible »).
   Il utilise, dans l'ordre : le réglage « Python du modèle », l'environnement virtuel du modèle (`.venv`, `venv`, `env`), puis celui du logiciel. S'il manque numpy, pandas, scipy, scikit-learn ou joblib,
   il cherche tout seul un Python équipé (lanceur `py`, installations usuelles) et le mémorise. Sinon : Paramètres → Modèles de prédiction → **Détecter**, ou **Installer les dépendances** (pip, sans fenêtre).
4. Si le bandeau « Dossier du modèle introuvable » s'affiche : « Choisir le dossier du modèle… » (le dossier du modèle, `mmlab`, ou un dossier qui le contient, tout est accepté).
5. Paramètres → colle ta clé API Mistral → « Tester la clé » ; puis « Tester le modèle » (affiche les versions de MMLab, numpy, pandas, scikit-learn).

## Raccourci, icône et exécutable

- **Raccourci avec la vraie icône (le plus simple, 1 minute)** : double-clique sur `Creer_raccourci.bat`. Il cherche le Python qui a PySide6 et crée `MMLab` sur le Bureau
  et dans le menu Démarrer (clic droit → « Épingler à la barre des tâches »). Aucune console ne s'ouvre, et la barre des tâches affiche l'icône de MMLab (et plus celle de Python).
- **Exécutable `MMLab.exe`** : double-clique sur `Construire_exe.bat` (ou `Construire_exe.bat "C:\chemin\python.exe"` pour choisir le Python). Il installe PyInstaller, construit
  `dist\MMLab\MMLab.exe` (un dossier à garder entier ; le `.exe` seul ne fonctionne pas sans ses fichiers) puis crée les raccourcis vers lui.
- L'exécutable **n'embarque pas le modèle ni son Python** : il lance le modèle avec un Python à part (Paramètres → Modèles de prédiction → « Détecter » ou « Parcourir »).
  Sans Python configuré, il le dit au lieu de se relancer lui-même.
- Icône : `assets/mmlab.ico` (10 tailles, de 16 à 256 px) et `assets/mmlab.png`. Pour la redessiner : `python tools/make_icon.py` (nécessite `pip install pillow numpy`).
- Un `.exe` non signé peut déclencher SmartScreen (« Informations complémentaires » → « Exécuter quand même ») ou un antivirus : c'est normal pour un programme PyInstaller sans certificat.

## Premier usage (crypto)

1. **Entraînement** → saisis `Bitcoin` → « Télécharger le marché » (fichier dans `Téléchargements\MMLab\`) → « Entraîner le modèle ».
   Le suivi s'affiche en direct (phases, essais journalisés, AUC au fil des essais).
2. **Nouveau chat** → `Bitcoin` → la réponse arrive. Le sélecteur à droite de la barre (nom du modèle avec chevron) choisit le modèle (Crypto, Actions, ETF, Forex…) : toujours à la main.

Sans entraînement préalable, ou si le protocole conclut « preuves insuffisantes », il n'y a **aucune prédiction** : le logiciel l'affiche
et propose d'aller à Entraînement. Il n'invente jamais un « ça monte ».

## Les modes

| Mode | Ce qui se passe |
|---|---|
| **Complet** | télécharge → audite → prédit avec le champion (lecture seule) → **relecture Mistral** → réponse |
| **Speed** | idem, sans Mistral et sans seconde vérification |
| **Entraînement** | page dédiée (pas un chat) : télécharge, entraîne, visualise |

Aucun mode ne met à jour de poids pendant une requête. Mistral ne décide d'aucun verdict : sa phrase est refusée si elle ne reprend pas
à l'identique les valeurs du modèle (symbole, date, probabilité, décision) ; le logiciel affiche alors sa propre phrase.

## Modèles

Un « modèle » = un profil (nom + marché + espace de travail séparé) ; le moteur est commun. Paramètres → Mes modèles → Ajouter.
Chaque modèle a son propre registre, journal d'essais et jeu de données dans `%APPDATA%\MMLabUI\models\<nom>\`.
**ETF** utilise les règles « actions » du modèle (le modèle n'a pas de marché `etf`).

## Limites connues

- Téléchargement automatique : **Binance uniquement** (crypto). Actions, ETF, Forex : bouton « + » (CSV Yahoo / Stooq / générique, ou onglet Données).
- Le **test final** du protocole ne se consulte pas à volonté : une confirmation s'affiche si un symbole l'a déjà ouvert.
- Saisie vocale : déclenche la dictée de Windows (Win + H) ; il faut « Reconnaissance vocale en ligne » activée dans Windows.
- Anglais : libellés fixes seulement ; les phrases de résultat restent en français. Animations personnalisées : plus tard.
- Données : `%APPDATA%\MMLabUI` (historique, réglages, modèles). En cas de plantage : `%APPDATA%\MMLabUI\error.log`.

## Tests

`python -m unittest discover -s tests -v` (définir `MMLAB_MODEL_ROOT` si l'interface n'est pas dans le dossier du modèle).
49 tests : le cœur avec le vrai modèle (sans réseau) et l'interface (faux Qt, ou vrai Qt hors écran si PySide6 est installé).

## Structure

```
LANCER_MMLab.pyw          lanceur sans console
Creer_raccourci.bat       raccourcis Bureau + menu Démarrer avec l'icône
Construire_exe.bat        construit dist\\MMLab\\MMLab.exe
assets/                   mmlab.ico, mmlab.png (icône)
tools/                    make_icon.py, creer_raccourci.ps1
mmlab_gui/bridge/         mmlab_bridge.py : pont JSON vers le modèle (fichier NEUF, s'exécute dans le Python du modèle)
mmlab_gui/core/           logique sans Qt : Binance, Mistral, verdict, extraction des graphiques, pipeline, historique
mmlab_gui/ui/             fenêtres Qt (PySide6) : barre latérale, chat, entraînement, paramètres
mmlab_gui/data/           welcome_phrases.json : les 35 phrases d'accueil (modifiables)
```

## Apparence (d'après le prototype)

Deux palettes, au choix dans Paramètres → Profil → Thème : **Automatique** (suit Windows), **Sombre** (Menthe fumée), **Clair** (Papier & Encre).
Le changement est immédiat (la fenêtre se reconstruit). Les couleurs sont dans `mmlab_gui/ui/theme.py` ; les trois points de mode en sont tirés
(Complet = primaire, Speed = accent, Entraînement = alerte). Barre latérale : une fois repliée, elle disparaît ; le bouton pour la rouvrir est en haut à gauche.
La page Entraînement garde sa structure d'origine (seules les couleurs changent).

## Renommer un mode

Les libellés sont dans `mmlab_gui/i18n.py` (clés `nav.offline` et `mode.offline` pour le mode Complet). L'identifiant interne reste `offline` : l'historique existant n'est pas touché.
