"""Phrases d'accueil : un titre (« Bonjour Marc. ») et une ligne grise dessous, choisis selon l'heure, le jour de la semaine, la saison et la date.

Même schéma que le prototype : titre = salutation du moment + prénom ; sous-titre = une phrase + « · » + le jour de la semaine. Une date particulière
(Noël, 14 juillet…) remplace le titre. Le choix est stable pendant une même heure : rouvrir le logiciel ne change pas la phrase à chaque fois.
"""
from __future__ import annotations

import json
import random
from datetime import datetime
from functools import lru_cache

from .. import paths

FALLBACK = {"greetings": {"morning": ["Bonjour {name}."], "afternoon": ["Bonjour {name}."], "evening": ["Bonsoir {name}."], "night": ["Bonsoir {name}."]},
            "dates": {}, "lines": [], "weekday": [], "season": {}}


@lru_cache(maxsize=1)
def load_phrases() -> dict:
    try:
        d = json.loads(paths.data_file("welcome_phrases.json").read_text(encoding="utf-8"))
        return d if isinstance(d, dict) and "greetings" in d else FALLBACK
    except (OSError, ValueError):
        return FALLBACK


def period_of(hour: int) -> str:
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 18:
        return "afternoon"
    if 18 <= hour < 23:
        return "evening"
    return "night"


def season_of(month: int) -> str:
    return "spring" if month in (3, 4, 5) else "summer" if month in (6, 7, 8) else "autumn" if month in (9, 10, 11) else "winter"


def _fill(text: str, name: str) -> str:
    out = text.replace("{name}", name or "")
    return out.replace(" ,", ",").replace("  ", " ").replace(" !", " !").strip()


def pick_welcome(now: datetime | None = None, name: str = "") -> tuple[str, str]:
    """(titre, sous-titre) pour l'écran d'accueil."""
    now = now or datetime.now()
    d = load_phrases()
    rng = random.Random(now.strftime("%Y-%m-%d-%H"))
    dated = d.get("dates", {}).get(now.strftime("%m-%d"))
    greetings = d["greetings"].get(period_of(now.hour)) or ["Bonjour {name}."]
    title = _fill(dated or rng.choice(greetings), name)
    lines = d.get("lines") or []
    line = lines[(now.hour + now.weekday()) % len(lines)] if lines else ""
    parts = [line] if line else []
    if not dated:
        wd = d.get("weekday") or []
        if len(wd) == 7:
            parts.append(wd[now.weekday()])
    elif d.get("season"):
        parts.append(d["season"].get(season_of(now.month), ""))
    sub = " · ".join(x for x in parts if x)
    return title, (sub[0].upper() + sub[1:] + ".") if sub else ""


def pick_phrase(now: datetime | None = None, name: str = "") -> str:
    """Titre et sous-titre sur une seule ligne (compatibilité)."""
    title, sub = pick_welcome(now, name)
    return f"{title} {sub}".strip()
