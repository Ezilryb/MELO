"""Profils de modèles : un nom, un marché, un espace de travail séparé.

Le moteur MMLab est commun ; ce qui change d'un « modèle » à l'autre, c'est le marché (règles de coûts, calendrier) et l'espace de
travail (registre des modèles entraînés, journal des essais, données importées). Dupliquer un modèle = créer un profil de plus.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .. import paths

MARKET_LABELS = {"crypto": "Crypto", "equity": "Actions", "etf": "ETF", "fx": "Forex", "futures": "Futures"}
AUTO_DOWNLOAD = {"crypto": "binance"}  # marchés pour lesquels le téléchargement automatique existe
# Le modèle (MMLab 0.3.0) ne connaît que crypto, equity, fx et futures : un ETF coté suit les règles « equity » (jours ouvrés, dividendes, fractionnements).
MODEL_MARKET = {"etf": "equity"}


@dataclass
class Profile:
    id: str
    name: str
    market: str
    created_at: str = ""

    @property
    def market_label(self) -> str:
        return MARKET_LABELS.get(self.market, self.market)

    @property
    def model_market(self) -> str:
        """Nom du marché tel que le modèle le comprend."""
        return MODEL_MARKET.get(self.market, self.market)

    @property
    def can_auto_download(self) -> bool:
        return self.market in AUTO_DOWNLOAD

    # espaces de travail --------------------------------------------------------------------------------------------
    def root(self, base: Path | None = None) -> Path:
        return (base or paths.app_dir()) / "models" / self.id

    def store_dir(self, base: Path | None = None) -> Path:
        return self.root(base) / "store"

    def workspace_dir(self, base: Path | None = None) -> Path:
        return self.root(base) / "workspace"

    def studies_dir(self, base: Path | None = None) -> Path:
        return self.workspace_dir(base) / "studies"


DEFAULTS = [Profile("crypto", "Crypto", "crypto"), Profile("actions", "Actions", "equity"),
            Profile("etf", "ETF", "etf"), Profile("forex", "Forex", "fx")]


def slugify(name: str) -> str:
    t = unicodedata.normalize("NFKD", name)
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", "-", t).strip("-")[:32] or "modele"


class ProfileBook:
    def __init__(self, path: Path | None = None):
        self.path = path or (paths.app_dir() / "profiles.json")
        self.profiles: list[Profile] = []
        self.load()

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.profiles = [Profile(**p) for p in raw]
        except (OSError, ValueError, TypeError):
            self.profiles = []
        if not self.profiles:
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self.profiles = [Profile(p.id, p.name, p.market, now) for p in DEFAULTS]
            self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(p) for p in self.profiles], ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def get(self, pid: str) -> Profile | None:
        return next((p for p in self.profiles if p.id == pid), None)

    def first(self, pid: str | None = None) -> Profile:
        return (self.get(pid) if pid else None) or self.profiles[0]

    def add(self, name: str, market: str) -> Profile:
        name = name.strip()
        if not name:
            raise ValueError("Le modèle doit avoir un nom.")
        if any(p.name.lower() == name.lower() for p in self.profiles):
            raise ValueError(f"Un modèle s'appelle déjà « {name} ».")
        base, pid, k = slugify(name), None, 1
        pid = base
        while self.get(pid):
            k += 1
            pid = f"{base}-{k}"
        p = Profile(pid, name, market, datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.profiles.append(p)
        self.save()
        return p

    def rename(self, pid: str, name: str) -> None:
        p = self.get(pid)
        if p and name.strip():
            p.name = name.strip()
            self.save()

    def remove(self, pid: str) -> None:
        """Retire le profil de la liste. Les fichiers de son espace de travail ne sont jamais supprimés automatiquement."""
        if len(self.profiles) > 1:
            self.profiles = [p for p in self.profiles if p.id != pid]
            self.save()
