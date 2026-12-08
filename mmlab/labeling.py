"""Contrat de prédiction : ce que le modèle prédit, à quel instant il décide, quand il entre et quand il sort.

Convention (identique à la 0.3.0) :
  * la décision est prise à la CLÔTURE de la barre t ; seules les données jusqu'à cette clôture sont connues ;
  * l'entrée simulée se fait au plus tôt à l'ouverture de la barre suivante (`delay_bars >= 1` est imposé : un modèle ne peut pas
    entrer au cours qu'il vient d'observer) ;
  * la sortie se fait `horizon` barres plus tard, à l'ouverture : rendement = ouverture[t + délai + horizon] / ouverture[t + délai] − 1 ;
  * l'étiquette d'une ligne n'est donc connue qu'à l'ouverture de la barre t + délai + horizon : c'est la durée de « purge » à respecter
    entre une fenêtre d'entraînement et la fenêtre suivante.

Le contrat est SANS symbole dans sa clé de modèle : un modèle commun sert tous les marchés d'une même classe d'actifs.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class LabelSpec:
    """Ce que le modèle prédit : l'horizon et l'exécution (l'actif n'intervient pas)."""

    horizon: int = 1  # nombre de barres sur lequel le rendement est mesuré
    delay_bars: int = 1  # délai entre la décision (clôture de t) et l'exécution ; >= 1 imposé
    exec_price: str = "open"

    def __post_init__(self):
        if self.horizon < 1:
            raise ValueError("horizon doit être >= 1")
        if self.delay_bars < 1:
            raise ValueError("delay_bars doit être >= 1 : un ordre ne peut pas être exécuté au cours qui a servi à décider")
        if self.exec_price != "open":
            raise ValueError("seul le prix d'exécution « open » est pris en charge")

    @property
    def purge(self) -> int:
        """Nombre de barres avant lesquelles l'étiquette d'une ligne n'est pas encore connue."""
        return self.delay_bars + self.horizon

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PredictionContract:
    """Contrat haché : marché, instrument (informatif), horizon, délai d'exécution."""

    market: str
    instrument: str
    horizon: int = 1
    delay_bars: int = 1
    exec_price: str = "open"

    def __post_init__(self):
        self.label_spec()  # valide

    def label_spec(self) -> LabelSpec:
        return LabelSpec(self.horizon, self.delay_bars, self.exec_price)

    def as_dict(self) -> dict:
        return {"market": self.market, "horizon": self.horizon, "delay_bars": self.delay_bars, "exec_price": self.exec_price,
                "decision": "clôture de la barre t", "entry": "ouverture de la barre t + délai", "exit": "ouverture de la barre t + délai + horizon",
                "target": "direction du rendement net d'exécution (hausse / baisse), amplitude de la barre suivante", "scope": "modèle commun à la classe d'actifs"}

    def contract_hash(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
