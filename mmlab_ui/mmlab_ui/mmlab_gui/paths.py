"""Chemins de l'application : données utilisateur, dossier du modèle, téléchargements."""
from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "MMLab"


def app_dir() -> Path:
    """Dossier des données de l'interface (historique, réglages, espaces de travail des modèles)."""
    env = os.environ.get("MMLAB_UI_HOME")
    if env:
        p = Path(env)
    elif os.name == "nt":
        p = Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming"))) / "MMLabUI"
    else:
        p = Path.home() / ".mmlab_ui"
    p.mkdir(parents=True, exist_ok=True)
    return p


def package_dir() -> Path:
    return Path(__file__).resolve().parent


def bridge_script() -> Path:
    return package_dir() / "bridge" / "mmlab_bridge.py"


def asset(name: str) -> Path:
    """Fichier du dossier `assets` (icône), aussi bien en développement que dans l'exécutable."""
    return package_dir().parent / "assets" / name


def data_file(name: str) -> Path:
    return package_dir() / "data" / name


def default_downloads() -> Path:
    return Path.home() / "Downloads"


def is_model_root(p: Path) -> bool:
    return (p / "mmlab" / "__init__.py").is_file() and (p / "mmlab" / "protocol.py").is_file()


def normalize_model_root(p: Path) -> Path | None:
    """Accepte le dossier du modèle, le dossier `mmlab` lui-même, un dossier qui le contient, ou un parent direct : retourne le bon dossier."""
    p = Path(p)
    if is_model_root(p):
        return p
    if p.name == "mmlab" and is_model_root(p.parent):
        return p.parent
    try:
        for c in sorted(c for c in p.iterdir() if c.is_dir())[:200]:
            if is_model_root(c):
                return c
    except OSError:
        pass
    return None


def find_model_root(start: Path | None = None) -> Path | None:
    """Cherche le dossier du modèle (celui qui contient `mmlab/`) autour de l'interface : dossier courant, parents, voisins."""
    env = os.environ.get("MMLAB_MODEL_ROOT")
    if env and is_model_root(Path(env)):
        return Path(env)
    start = (start or package_dir().parent).resolve()
    bases = [start, *list(start.parents)[:4]]
    for base in bases:
        if is_model_root(base):
            return base
    for base in bases:
        try:
            children = sorted(c for c in base.iterdir() if c.is_dir())[:200]
        except OSError:
            continue
        for c in children:
            if is_model_root(c):
                return c
    return None
