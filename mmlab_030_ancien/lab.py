"""Laboratoire quantitatif : trois environnements indépendants autour d'un magasin de données commun.

    espace de travail/
      donnees/        magasin de données brutes (incrémental, journal des mises à jour)
      recherche/      expériences pré-enregistrées (Phase 8 : hypothèses, walk-forward, verdicts)
      validation/     registre de modèles (versions, artefacts, validation, promotions) — SEUL environnement qui entraîne
      prediction/     registre chaîné des prédictions et de leurs résultats — SEUL environnement qui prédit

L'indépendance est concrète, pas seulement conceptuelle :
  * chaque environnement a son propre stockage ;
  * l'environnement de prédiction n'ouvre le registre de modèles qu'en LECTURE SEULE et n'importe aucun code
    d'entraînement (vérifié par un test) : il ne peut ni créer, ni modifier, ni promouvoir un modèle ;
  * la validation évalue un modèle par le chemin exact de la production (`predict.score_frame`).
Ce sont des modules et des bases séparés d'un même paquet Python, pas des services déployés séparément.

Boucle quotidienne (`daily`) : mise à jour des données → rapprochement des résultats → bilan de santé → réentraînement
si une échéance ou une alerte le justifie → prédiction avec le champion en place.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import DataConnector, Dataset
from .data_pipeline import DataStore, UpdateReport
from .markets import get_market
from .model_registry import ModelRegistry
from .monitor import MonitorPolicy, health_check, reconcile
from .predict import PredictionEngine
from .registry import ExperimentRegistry, PaperLedger
from .retrain import RetrainPolicy, cycle_due, policy_key, run_cycle


class QuantLab:
    def __init__(self, workspace, connector: DataConnector, retrain_policy: RetrainPolicy | None = None,
                 monitor_policy: MonitorPolicy | None = None):
        self.root = Path(workspace)
        self.connector = connector
        self.retrain_policy = retrain_policy or RetrainPolicy()
        self.monitor_policy = monitor_policy or MonitorPolicy()
        self.data = DataStore(self.root / "donnees")
        self.research_dir = self.root / "recherche"
        self.validation_dir = self.root / "validation"
        self.prediction_dir = self.root / "prediction"
        for d in (self.research_dir, self.validation_dir, self.prediction_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.registry = ModelRegistry(self.validation_dir / "modeles")  # environnement de validation : écriture
        self.ledger = PaperLedger(self.prediction_dir / "predictions.sqlite")  # environnement de prédiction : ajout seul
        self._readonly = ModelRegistry(self.validation_dir / "modeles", readonly=True)  # ce que voit la prédiction
        self.engine = PredictionEngine(self._readonly, self.ledger)
        self._opened = [self.registry, self.ledger, self._readonly]
        self._datasets: dict[tuple, Dataset] = {}  # jeux préparés, invalidés à chaque mise à jour des données

    # -- cycle de vie -----------------------------------------------------------------------------------
    def close(self) -> None:
        for r in self._opened:
            r.close()
        self._opened = []

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- données ------------------------------------------------------------------------------------------
    def update_data(self, market: str, symbol: str, now=None, **kwargs) -> UpdateReport:
        report = self.data.update(self.connector, get_market(market), symbol, now=now, **kwargs)
        self._datasets = {k: v for k, v in self._datasets.items() if k[:2] != (market, symbol)}
        return report

    def dataset(self, market: str, symbol: str, asof=None) -> Dataset:
        k = (market, symbol, None if asof is None else pd.Timestamp(asof).isoformat())
        if k not in self._datasets:
            self._datasets[k] = self.data.dataset(get_market(market), symbol, end=asof)
        return self._datasets[k]

    def key(self, market: str, symbol: str) -> str:
        return policy_key(self.dataset(market, symbol), self.retrain_policy)

    # -- environnement de validation ----------------------------------------------------------------------
    def build(self, market: str, symbol: str, force: bool = False, health: dict | None = None) -> dict:
        """Cycle d'entraînement / validation / décision (initial ou périodique) pour un actif."""
        return run_cycle(self.registry, self.dataset(market, symbol), self.retrain_policy, health, force)

    # -- environnement de prédiction ------------------------------------------------------------------------
    def predict(self, market: str, symbol: str, asof=None, record: bool = True) -> dict:
        ds = self.dataset(market, symbol)
        return self.engine.predict(ds, policy_key(ds, self.retrain_policy), asof, record)

    def monitor(self, market: str, symbol: str) -> dict:
        """Rapproche les résultats connus puis dresse le bilan de santé du champion."""
        ds = self.dataset(market, symbol)
        key = policy_key(ds, self.retrain_policy)
        rec = reconcile(self.ledger, ds, key)
        return {**health_check(self._readonly, self.ledger, ds, key, self.monitor_policy), "reconciliation": rec}

    def daily(self, market: str, symbol: str, now=None, monitor: bool = True) -> dict:
        """Une journée de fonctionnement : données → suivi → réentraînement éventuel → prédiction.

        `monitor=False` saute le bilan de santé (plus coûteux) : le réentraînement ne suit alors que l'échéance périodique.
        """
        upd = self.update_data(market, symbol, now=now)
        ds = self.dataset(market, symbol)
        key = policy_key(ds, self.retrain_policy)
        health = None
        if monitor:
            health = {**health_check(self._readonly, self.ledger, ds, key, self.monitor_policy), "reconciliation": reconcile(self.ledger, ds, key)}
        cycle = None
        due, why = cycle_due(self.registry, ds, self.retrain_policy, health)
        if due:
            cycle = run_cycle(self.registry, ds, self.retrain_policy, health, force=True)
            cycle["cycle_reason"] = why  # la vraie raison de l'échéance, pas « cycle demandé explicitement »
        prediction = self.engine.predict(ds, key, record=True)
        return {"data": upd.to_dict(), "health": health, "cycle": cycle, "cycle_reason": why, "prediction": prediction}

    # -- environnement de recherche -------------------------------------------------------------------------
    def research(self, assets: list[tuple[str, str]], cfg=None) -> pd.DataFrame:
        """Étude de la Phase 8 (walk-forward, références, verdicts) sur plusieurs actifs, journalisée à part."""
        from .pipeline import StudyConfig, evaluate_dataset, finalize_study

        cfg = cfg or StudyConfig(name="recherche")
        with ExperimentRegistry(self.research_dir / "experiences.sqlite") as reg:
            results = [evaluate_dataset(self.dataset(m, s), cfg, reg) for m, s in assets]
            return finalize_study(results, cfg, reg)
