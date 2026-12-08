"""Relecture par Mistral : mise en forme de la réponse et signalement d'incohérences. Il ne contrôle ni ne modifie le verdict.

Garde-fou : la phrase renvoyée par Mistral n'est affichée que si elle contient À L'IDENTIQUE chaque valeur de `verdict.facts`
(symbole, date, probabilité, décision). Sinon la phrase locale est affichée et la relecture est marquée « non conforme ».
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

from .verdict import Verdict

API_URL = "https://api.mistral.ai/v1/chat/completions"
MODELS_URL = "https://api.mistral.ai/v1/models"

SYSTEM_PROMPT = (
    "Tu es un relecteur de résultats chiffrés produits par un modèle quantitatif. Tu reçois un objet JSON avec : "
    "`donnees` (les résultats), `phrase_modele` (la phrase de référence) et `valeurs_a_conserver` (des textes qui doivent apparaître "
    "mot pour mot dans ta phrase).\n"
    "Règles absolues :\n"
    "1. Tu ne modifies, n'arrondis, ne recalcules et n'inventes AUCUN chiffre, date, symbole ni décision.\n"
    "2. Tu ne donnes aucun conseil d'investissement et tu ne changes pas le sens du verdict.\n"
    "3. Ta phrase suit la structure de `phrase_modele` et reste quasi identique d'une requête à l'autre ; tu ne la rends pas plus longue.\n"
    "4. `erreur` vaut true seulement si `donnees` est incohérent ou inutilisable (valeur manquante, probabilité hors de 0–100 %, statuts contradictoires, "
    "avertissement bloquant). Un marché qui peut monter ou baisser n'est PAS une erreur. Dans le doute, `erreur` vaut false.\n"
    "5. `details` liste en phrases courtes chaque anomalie constatée (liste vide s'il n'y en a pas).\n"
    "Réponds UNIQUEMENT par un objet JSON : {\"phrase\": str, \"erreur\": bool, \"details\": [str]}."
)


@dataclass
class ReviewResult:
    ok: bool  # la relecture a abouti et sa phrase est conforme
    phrase: str  # phrase à afficher (celle de Mistral si conforme, sinon la phrase locale)
    error_flag: bool = False  # Mistral signale une incohérence
    details: list[str] = field(default_factory=list)
    note: str = ""  # explication si la relecture est indisponible ou non conforme
    model: str = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _post(url: str, headers: dict, body: dict, timeout: float = 45.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
        return json.loads(r.read().decode("utf-8"))


def _get(url: str, headers: dict, timeout: float = 20.0) -> dict:
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
        return json.loads(r.read().decode("utf-8"))


def missing_facts(phrase: str, facts: list[str]) -> list[str]:
    return [f for f in facts if f not in phrase]


def _http_message(e: urllib.error.HTTPError) -> str:
    if e.code in (401, 403):
        return "clé API refusée par Mistral (vérifie-la dans Paramètres)"
    if e.code == 429:
        return "limite de requêtes Mistral atteinte, réessaie dans un instant"
    return f"Mistral a répondu HTTP {e.code}"


def review(verdict: Verdict, api_key: str, model: str, post: Callable[..., dict] = _post) -> ReviewResult:
    if not api_key:
        return ReviewResult(False, verdict.phrase, note="clé API Mistral absente : relecture ignorée (Paramètres)", model=model)
    body = {
        "model": model, "temperature": 0, "max_tokens": 500, "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": json.dumps({"donnees": verdict.payload, "phrase_modele": verdict.phrase, "valeurs_a_conserver": verdict.facts},
                                                            ensure_ascii=False)}],
    }
    try:
        data = post(API_URL, {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "Accept": "application/json"}, body)
        content = data["choices"][0]["message"]["content"]
        out = json.loads(content)
        phrase, flag, details = str(out["phrase"]).strip(), bool(out.get("erreur", False)), [str(x) for x in out.get("details", [])]
    except urllib.error.HTTPError as e:
        return ReviewResult(False, verdict.phrase, note=_http_message(e), model=model)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return ReviewResult(False, verdict.phrase, note=f"Mistral injoignable ({e})", model=model)
    except (KeyError, IndexError, ValueError, TypeError):
        return ReviewResult(False, verdict.phrase, note="réponse de Mistral illisible : phrase locale affichée", model=model)
    miss = missing_facts(phrase, verdict.facts)
    if miss:
        return ReviewResult(False, verdict.phrase, flag, details, note="la relecture Mistral ne reprend pas les valeurs exactes du modèle : phrase locale affichée", model=model)
    return ReviewResult(True, phrase, flag, details, model=model)


def test_key(api_key: str, get: Callable[..., dict] = _get) -> tuple[bool, str]:
    """Vérifie la clé en listant les modèles (aucune génération, aucun coût de tokens)."""
    if not api_key:
        return False, "Aucune clé saisie."
    try:
        data = get(MODELS_URL, {"Authorization": f"Bearer {api_key}", "Accept": "application/json"})
        n = len(data.get("data", [])) if isinstance(data, dict) else 0
        return True, f"Clé valide ({n} modèles accessibles)."
    except urllib.error.HTTPError as e:
        return False, _http_message(e).capitalize() + "."
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return False, f"Mistral injoignable : {e}"
