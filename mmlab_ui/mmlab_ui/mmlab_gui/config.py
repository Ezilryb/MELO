"""Réglages de l'application (JSON) et clé API Mistral (coffre du système si disponible)."""
from __future__ import annotations

import getpass
import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from . import paths

SERVICE = "MMLabUI"
KEY_NAME = "mistral_api_key"


@dataclass
class Settings:
    language: str = "fr"
    theme: str = "auto"  # auto (suit Windows) | dark (Menthe fumée) | light (Papier & Encre)
    user_name: str = ""
    model_root: str = ""  # dossier qui contient `mmlab/` (détecté automatiquement si vide)
    python_path: str = ""  # interpréteur qui exécute le modèle (celui de l'interface si vide)
    downloads_dir: str = ""  # vide = dossier Téléchargements de l'utilisateur
    quote_asset: str = "USDT"
    mistral_model: str = "mistral-small-latest"
    final_bars: int = 500
    fast_training: bool = False
    sidebar_collapsed: bool = False
    last_profile: str = "crypto"

    def display_name(self) -> str:
        if self.user_name.strip():
            return self.user_name.strip()
        try:
            return getpass.getuser().capitalize()
        except Exception:  # noqa: BLE001
            return "Utilisateur"

    def downloads(self) -> Path:
        base = Path(self.downloads_dir) if self.downloads_dir else paths.default_downloads()
        return base / "MMLab"

    def resolved_model_root(self) -> Path | None:
        if self.model_root:
            found = paths.normalize_model_root(Path(self.model_root))
            if found:
                return found
        return paths.find_model_root()


class SettingsStore:
    def __init__(self, path: Path | None = None):
        self.path = path or (paths.app_dir() / "settings.json")

    def load(self) -> Settings:
        s = Settings()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            names = {f.name for f in fields(Settings)}
            for k, v in raw.items():
                if k in names:
                    setattr(s, k, v)
        except (OSError, ValueError):
            pass
        return s

    def save(self, s: Settings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(s), ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)


# -- clé API : coffre du système (Windows Credential Manager) via `keyring` si installé, sinon fichier local ------------
def _key_file() -> Path:
    return paths.app_dir() / "mistral.key"


def get_api_key() -> str:
    env = os.environ.get("MISTRAL_API_KEY")
    if env:
        return env.strip()
    try:
        import keyring  # type: ignore

        v = keyring.get_password(SERVICE, KEY_NAME)
        if v:
            return v
    except Exception:  # noqa: BLE001
        pass
    try:
        return _key_file().read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def set_api_key(key: str) -> str:
    """Enregistre la clé. Retourne l'emplacement utilisé : « coffre du système », « fichier local » ou « supprimée »."""
    key = (key or "").strip()
    if not key:
        try:
            import keyring  # type: ignore

            keyring.delete_password(SERVICE, KEY_NAME)
        except Exception:  # noqa: BLE001
            pass
        _key_file().unlink(missing_ok=True)
        return "supprimée"
    try:
        import keyring  # type: ignore

        keyring.set_password(SERVICE, KEY_NAME, key)
        _key_file().unlink(missing_ok=True)
        return "coffre du système"
    except Exception:  # noqa: BLE001
        f = _key_file()
        f.write_text(key, encoding="utf-8")
        try:
            os.chmod(f, 0o600)
        except OSError:
            pass
        return "fichier local"
