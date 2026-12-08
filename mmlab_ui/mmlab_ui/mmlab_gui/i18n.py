"""Textes fixes de l'interface (français par défaut, anglais disponible). Les phrases de résultat produites par le modèle restent en français."""
from __future__ import annotations

FR = {
    "app.name": "MMLab",
    "nav.new_chat": "Nouveau chat", "nav.offline": "Complet", "nav.speed": "Speed", "nav.training": "Entraînement", "nav.settings": "Paramètres",
    "nav.history": "Historique", "nav.collapse": "Replier la barre latérale", "nav.expand": "Déplier la barre latérale", "nav.history_empty": "Aucun chat pour l'instant.",
    "mode.offline": "Complet", "mode.speed": "Speed", "mode.training": "Entraînement",
    "mode.offline.desc": "Analyse complète : prédiction du modèle, relue et mise en forme par Mistral",
    "mode.speed.desc": "Prédiction directe, sans Mistral ni seconde vérification",
    "mode.training.desc": "Télécharger un marché, entraîner et suivre l'entraînement",
    "chat.placeholder": "Écris un marché : Bitcoin, ETH, SOL/USDT…", "chat.send": "Envoyer", "chat.stop": "Arrêter", "chat.attach": "Joindre un fichier CSV…",
    "chat.attach_title": "Choisir un fichier de données (CSV)", "chat.mic": "Saisie vocale (dictée Windows)", "chat.model": "Modèle utilisé",
    "chat.reflection": "Réflexion", "chat.no_model_root": "Dossier du modèle introuvable : indique-le dans Paramètres.",
    "chat.open_settings": "Paramètres", "chat.pick_root": "Choisir le dossier du modèle…", "chat.not_a_model_root": "Ce dossier ne contient pas le modèle MMLab : il faut le dossier qui contient « mmlab ».", "chat.suggestions": "Suggestions", "chat.mode_badge": "Mode",
    "chat.go_training": "Aller à Entraînement", "chat.open_folder": "Ouvrir le dossier des données", "chat.voice_unavailable": "La dictée vocale n'est disponible que sous Windows (Win + H).",
    "chat.thinking.0": "Je réfléchis…", "chat.thinking.1": "Je consulte le marché…", "chat.thinking.2": "Je fais les calculs…", "chat.thinking.3": "Encore un instant…",
    "chat.sigh": "*soupir*", "chat.cancelled": "Opération annulée.", "chat.error_title": "Impossible de terminer",
    "card.review_ok": "Relecture Mistral : aucune anomalie signalée", "card.review_flag": "Relecture Mistral : anomalie(s) signalée(s)",
    "card.review_off": "Relecture Mistral non appliquée", "card.speed": "Mode Speed : pas de relecture Mistral, pas de seconde vérification",
    "card.disclaimer": "Estimation probabiliste produite en simulation ; aucune garantie de résultat. Ce n'est pas un conseil d'investissement.",
    "card.details": "Détails techniques",
    "hist.time": "Heure", "hist.date": "Date", "hist.model": "Modèle", "hist.market": "Marché", "hist.symbol": "Symbole", "hist.mode": "Mode", "hist.messages": "Messages",
    "hist.status": "Dernier résultat", "hist.rename": "Renommer", "hist.delete": "Supprimer", "hist.rename_title": "Renommer le chat", "hist.rename_label": "Nouveau titre :",
    "hist.delete_confirm": "Supprimer ce chat définitivement ?",
    "train.title": "Entraînement", "train.picker": "Modèle et marché", "train.model": "Modèle", "train.market": "Marché à entraîner",
    "train.market_hint": "Bitcoin, ETH, SOL/USDT…", "train.tab_data": "Données", "train.tab_run": "Entraînement", "train.tab_stats": "Statistiques du modèle",
    "train.download": "Télécharger le marché", "train.browse": "Choisir un fichier CSV…", "train.files": "Fichiers d'entraînement", "train.downloads_folder": "Dossier de téléchargement",
    "train.dataset_col.symbol": "Symbole", "train.dataset_col.bars": "Chandelles", "train.dataset_col.period": "Période", "train.dataset_col.source": "Origine",
    "train.final_bars": "Barres du test final", "train.fast": "Protocole allégé (plus rapide, moins complet)", "train.panel": "Modèle commun (toutes les cryptos du dépôt)", "train.panel_tip": "Un seul apprentissage sur tous les marchés téléchargés (au moins 3), stablecoins exclus : plus d'observations et utilisable sur des marchés récents.", "train.panel_name": "le modèle commun", "train.panel_need": "Le modèle commun demande au moins 3 marchés téléchargés ({n} trouvé(s)). Télécharge-en d'autres dans l'onglet Données.", "train.panel_info": "Modèle commun sur {n} marchés du dépôt.", "train.start": "Entraîner le modèle", "train.stop": "Arrêter",
    "train.no_dataset": "Aucun fichier sélectionné : télécharge un marché ou choisis un fichier CSV.", "train.phase.data": "Données préparées", "train.phase.inner_cv": "Réglage des modèles (validation imbriquée)",
    "train.phase.outer_wf": "Validation glissante", "train.phase.candidate": "Essais comptés pour la correction des tests multiples", "train.phase.final_test": "Test final verrouillé",
    "train.phase.reports": "Rapports", "train.elapsed": "Temps écoulé", "train.trials": "Essais journalisés", "train.recent": "Derniers essais", "train.running": "Entraînement en cours…",
    "train.finished": "Entraînement terminé", "train.confirm_title": "Test final déjà consulté",
    "train.confirm_text": "Le test final de {symbol} a déjà été consulté {n} fois dans cet espace de travail. Chaque nouvelle consultation sur des données qui se recouvrent réduit la valeur statistique du résultat. Continuer ?",
    "stats.candles": "Chandelles vues à l'entraînement", "stats.hours": "Heures d'entraînement", "stats.runs": "Séances", "stats.champion": "Modèle champion", "stats.no_champion": "Aucun champion",
    "stats.last_study": "Dernière étude", "stats.criteria": "Critères du test final satisfaits", "stats.history": "Historique des séances", "stats.empty": "Aucune séance d'entraînement pour ce modèle.",
    "stats.charts": "Graphiques de la dernière étude", "stats.note": "Les chandelles et heures sont cumulées sur toutes les séances de ce modèle. Un nombre élevé ne prouve pas qu'un modèle soit meilleur.",
    "set.title": "Paramètres", "set.profile": "Profil", "set.user_name": "Ton nom", "set.language": "Langue du logiciel", "set.language_note": "La langue s'applique au prochain démarrage.",
    "set.mistral": "Mistral (relecture des résultats)", "set.api_key": "Clé API Mistral", "set.api_key_ph": "Colle ta clé ici", "set.api_key_saved": "Clé enregistrée ({where}).",
    "set.mistral_model": "Modèle Mistral", "set.test_key": "Tester la clé", "set.save_key": "Enregistrer la clé", "set.model": "Modèle de prédiction (MMLab)", "set.model_root": "Dossier du modèle",
    "set.model_root_hint": "Le dossier qui contient « mmlab »", "set.python": "Python du modèle", "set.python_hint": "Vide = celui de l'interface", "set.test_model": "Tester le modèle", "set.browse": "Parcourir…",
    "set.data": "Données", "set.downloads": "Dossier de téléchargement", "set.quote": "Monnaie de cotation (crypto)", "set.models": "Mes modèles", "set.add_model": "Ajouter un modèle", "set.model_name": "Nom du modèle",
    "set.model_market": "Marché", "set.remove_model": "Retirer de la liste", "set.storage": "Gestion du stockage", "set.storage_info": "Historique : {hist} · Données téléchargées : {dl}",
    "set.select_range": "Cocher la plage", "set.from": "Du", "set.to": "Au", "set.delete_selected": "Supprimer la sélection", "set.delete_confirm": "Supprimer définitivement {n} chat(s) cochés ?",
    "set.storage_empty": "Aucun chat enregistré.", "set.later": "Animations personnalisées : bientôt (icônes à importer pour faire patienter).", "set.save": "Enregistrer", "set.saved": "Paramètres enregistrés.",
    "set.open_folder": "Ouvrir le dossier",
    "common.ok": "OK", "common.cancel": "Annuler", "common.yes": "Oui", "common.no": "Non", "common.error": "Erreur",
}

EN = {
    "nav.new_chat": "New chat", "nav.offline": "Full", "nav.speed": "Speed", "nav.training": "Training", "nav.settings": "Settings",
    "nav.history": "History", "nav.collapse": "Collapse sidebar", "nav.expand": "Expand sidebar", "nav.history_empty": "No chats yet.",
    "mode.offline": "Full", "mode.speed": "Speed", "mode.training": "Training",
    "mode.offline.desc": "Full analysis: model prediction, reviewed and formatted by Mistral", "mode.speed.desc": "Direct prediction, no Mistral and no second check",
    "mode.training.desc": "Download a market, train and watch the training",
    "chat.placeholder": "Type a market: Bitcoin, ETH, SOL/USDT…", "chat.send": "Send", "chat.stop": "Stop", "chat.attach": "Attach a CSV file…",
    "chat.attach_title": "Choose a data file (CSV)", "chat.mic": "Voice input (Windows dictation)", "chat.model": "Model used",
    "chat.reflection": "Reasoning", "chat.no_model_root": "Model folder not found: set it in Settings.", "chat.open_settings": "Settings", "chat.pick_root": "Choose the model folder…", "chat.not_a_model_root": "This folder does not contain the MMLab model: pick the folder that contains “mmlab”.",
    "chat.go_training": "Go to Training", "chat.open_folder": "Open data folder", "chat.voice_unavailable": "Voice dictation is only available on Windows (Win + H).",
    "chat.thinking.0": "Thinking…", "chat.thinking.1": "Looking at the market…", "chat.thinking.2": "Crunching numbers…", "chat.thinking.3": "One more moment…", "chat.sigh": "*sigh*",
    "chat.cancelled": "Operation cancelled.", "chat.error_title": "Could not finish",
    "card.review_ok": "Mistral review: no anomaly reported", "card.review_flag": "Mistral review: anomaly reported", "card.review_off": "Mistral review not applied",
    "card.speed": "Speed mode: no Mistral review, no second check", "card.disclaimer": "Probabilistic estimate produced in simulation; no guarantee of outcome. Not investment advice.",
    "card.details": "Technical details",
    "hist.time": "Time", "hist.date": "Date", "hist.model": "Model", "hist.market": "Market", "hist.symbol": "Symbol", "hist.mode": "Mode", "hist.messages": "Messages",
    "hist.status": "Last result", "hist.rename": "Rename", "hist.delete": "Delete", "hist.rename_title": "Rename chat", "hist.rename_label": "New title:", "hist.delete_confirm": "Delete this chat permanently?",
    "train.title": "Training", "train.picker": "Model and market", "train.model": "Model", "train.market": "Market to train", "train.market_hint": "Bitcoin, ETH, SOL/USDT…",
    "train.tab_data": "Data", "train.tab_run": "Training", "train.tab_stats": "Model statistics", "train.download": "Download market", "train.browse": "Choose a CSV file…",
    "train.files": "Training files", "train.downloads_folder": "Download folder", "train.dataset_col.symbol": "Symbol", "train.dataset_col.bars": "Candles", "train.dataset_col.period": "Period",
    "train.dataset_col.source": "Origin", "train.final_bars": "Final-test bars", "train.fast": "Light protocol (faster, less complete)", "train.panel": "Shared model (every crypto in the store)", "train.panel_tip": "One training run on all downloaded markets (at least 3), stablecoins excluded: more observations, and usable on recent markets.", "train.panel_name": "the shared model", "train.panel_need": "The shared model needs at least 3 downloaded markets ({n} found). Download more in the Data tab.", "train.panel_info": "Shared model on {n} markets in the store.", "train.start": "Train the model", "train.stop": "Stop",
    "train.no_dataset": "No file selected: download a market or choose a CSV file.", "train.phase.data": "Data prepared", "train.phase.inner_cv": "Model tuning (nested validation)",
    "train.phase.outer_wf": "Walk-forward validation", "train.phase.candidate": "Trials counted for multiple-testing correction", "train.phase.final_test": "Locked final test",
    "train.phase.reports": "Reports", "train.elapsed": "Elapsed", "train.trials": "Logged trials", "train.recent": "Latest trials", "train.running": "Training in progress…",
    "train.finished": "Training finished", "train.confirm_title": "Final test already used",
    "train.confirm_text": "The final test for {symbol} has already been consulted {n} time(s) in this workspace. Each new look at overlapping data lowers the statistical value of the result. Continue?",
    "stats.candles": "Candles seen in training", "stats.hours": "Training hours", "stats.runs": "Sessions", "stats.champion": "Champion model", "stats.no_champion": "No champion",
    "stats.last_study": "Latest study", "stats.criteria": "Final-test criteria met", "stats.history": "Session history", "stats.empty": "No training session for this model yet.",
    "stats.charts": "Charts from the latest study", "stats.note": "Candles and hours are cumulated over all sessions of this model. A high number does not prove a model is better.",
    "set.title": "Settings", "set.profile": "Profile", "set.user_name": "Your name", "set.language": "Software language", "set.language_note": "The language applies at next start.",
    "set.mistral": "Mistral (result review)", "set.api_key": "Mistral API key", "set.api_key_ph": "Paste your key here", "set.api_key_saved": "Key saved ({where}).", "set.mistral_model": "Mistral model",
    "set.test_key": "Test key", "set.save_key": "Save key", "set.model": "Prediction model (MMLab)", "set.model_root": "Model folder", "set.model_root_hint": "The folder that contains “mmlab”",
    "set.python": "Model's Python", "set.python_hint": "Empty = the interface's own", "set.test_model": "Test the model", "set.browse": "Browse…", "set.data": "Data",
    "set.downloads": "Download folder", "set.quote": "Quote currency (crypto)", "set.models": "My models", "set.add_model": "Add a model", "set.model_name": "Model name", "set.model_market": "Market",
    "set.remove_model": "Remove from list", "set.storage": "Storage management", "set.storage_info": "History: {hist} · Downloaded data: {dl}", "set.select_range": "Tick range",
    "set.from": "From", "set.to": "To", "set.delete_selected": "Delete selection", "set.delete_confirm": "Permanently delete {n} ticked chat(s)?", "set.storage_empty": "No saved chats.",
    "set.later": "Custom animations: coming later (import icons to make waiting fun).", "set.save": "Save", "set.saved": "Settings saved.", "set.open_folder": "Open folder",
    "common.ok": "OK", "common.cancel": "Cancel", "common.yes": "Yes", "common.no": "No", "common.error": "Error",
}

_lang = "fr"


def set_language(lang: str) -> None:
    global _lang
    _lang = lang if lang in ("fr", "en") else "fr"


def language() -> str:
    return _lang


def t(key: str, **kw) -> str:
    text = (EN.get(key) if _lang == "en" else None) or FR.get(key) or key
    return text.format(**kw) if kw else text
