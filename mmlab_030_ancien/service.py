"""Façade « service » : requête JSON en entrée, résultat JSON en sortie.

C'est la couture par laquelle le moteur sera exposé aux clients (API HTTP, file de tâches, interface web).
Les droits (`Entitlements`) illustrent comment des formules payantes peuvent borner l'usage ; l'authentification,
la facturation et l'isolation entre clients restent à construire (voir la feuille de route).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .data import DataConnector, load_dataset
from .markets import get_market
from .pipeline import StudyConfig, evaluate_dataset, finalize_study
from .registry import ExperimentRegistry, code_fingerprint, to_jsonable


@dataclass(frozen=True)
class Entitlements:
    """Droits attachés à une formule commerciale (exemple)."""

    max_datasets: int = 2
    max_candidates: int = 3
    allowed_models: tuple = ("momentum", "meanrev", "ridge")


class ResearchService:
    def __init__(self, connector: DataConnector, registry_path=":memory:", entitlements: Entitlements | None = None):
        self.connector = connector
        self.registry = ExperimentRegistry(registry_path)
        self.entitlements = entitlements or Entitlements()

    def close(self) -> None:
        self.registry.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def run_study(self, request: dict) -> dict:
        """request = {"study": str, "datasets": [{"market": "equity", "symbol": "SPY"}], "candidates": [...], "overrides": {...}}"""
        e = self.entitlements
        datasets, candidates = request["datasets"], tuple(request.get("candidates", ("momentum", "ridge")))
        if len(datasets) > e.max_datasets:
            raise PermissionError(f"Formule limitée à {e.max_datasets} jeu(x) de données")
        if len(candidates) > e.max_candidates or any(c not in e.allowed_models for c in candidates):
            raise PermissionError(f"Modèles autorisés : {e.allowed_models} (maximum {e.max_candidates})")
        cfg = replace(StudyConfig(), name=request["study"], candidates=candidates, **request.get("overrides", {}))
        results = []
        for d in datasets:
            ds = load_dataset(self.connector, get_market(d["market"]), d["symbol"])
            results.append(evaluate_dataset(ds, cfg, self.registry))
        table = finalize_study(results, cfg, self.registry)
        return to_jsonable({
            "study": cfg.name, "code_version": code_fingerprint(), "n_trials": self.registry.count_trials(cfg.name),
            "quality": [r.dataset.quality.to_dict() for r in results], "results": table.to_dict("records"),
            "disclaimer": "Résultats de recherche sur données historiques ou simulées ; aucune garantie de performance ; ne constitue pas un conseil en investissement.",
        })

    def get_experiment(self, exp_id: int) -> dict:
        return to_jsonable(self.registry.get(exp_id))
