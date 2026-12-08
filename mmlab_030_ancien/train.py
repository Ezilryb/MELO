"""Entraînement : apprendre un modèle à partir de l'historique disponible à une date de coupure.

Ce que le modèle apprend : la PROBABILITÉ que le rendement capturable sur l'horizon choisi soit positif
(`P(hausse)`), pas un prix. Ses probabilités sont ensuite converties en position avec la formule d'espérance de la
feuille de route, E = p·G − (1−p)·L − C (voir `predict.py`) ; G et L sont estimés ici, sur l'entraînement seul.

Garanties contre la fuite d'information :
  * l'entraîneur ne reçoit que `bars[: coupure + 1]` : le futur n'existe pas pour lui ;
  * une ligne n'est utilisée que si son étiquette est déjà connue à la coupure (purge de délai + horizon) ;
  * le normaliseur est appris dans la fenêtre d'entraînement (il fait partie du modèle) ;
  * l'optimisation des hyperparamètres se fait par validation chronologique INTERNE à la fenêtre d'entraînement
    (`TimeSeriesSplit` avec intervalle de purge) : la période de validation du modèle n'est jamais touchée.

Apprentissage par lots (« batch ») : le modèle est figé après l'entraînement ; il n'apprend pas en ligne.
Une nouvelle version est produite par `retrain.py` et ne remplace l'ancienne qu'après validation.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import Dataset, data_fingerprint
from .feature_engineering import (LabelSpec, feature_columns, last_labelled_row, make_features, make_labels,
                                  model_key, schema_hash, valid_rows)
from .registry import code_fingerprint

KINDS = ("logit", "gbm")
DEFAULT_PARAMS = {"logit": {"C": 0.05}, "gbm": {"max_depth": 3, "max_iter": 60}}
# Grilles volontairement petites : chaque combinaison essayée est un degré de liberté de plus à surveiller.
GRIDS = {
    "logit": ({"C": 0.01}, {"C": 0.05}, {"C": 0.3}),
    "gbm": ({"max_depth": 2, "max_iter": 60}, {"max_depth": 3, "max_iter": 60}, {"max_depth": 3, "max_iter": 120}),
}
REFERENCE_ROWS = 5000  # nombre maximal de lignes d'entraînement conservées pour la détection de dérive


class InsufficientDataError(ValueError):
    """Pas assez d'observations (ou classes trop déséquilibrées) pour entraîner honnêtement un modèle."""


@dataclass(frozen=True)
class ModelSpec:
    """Recette d'un modèle : ce qui est prédit, comment c'est appris et comment la probabilité devient une position."""

    kind: str = "logit"  # "logit" (régression logistique) ou "gbm" (gradient boosting)
    horizon: int = 1
    delay_bars: int = 1
    exec_price: str = "open"
    window: int | None = None  # None : fenêtre extensible ; sinon, les `window` dernières lignes étiquetées
    tune: bool = True  # optimisation chronologique interne des hyperparamètres
    thr_mult: float = 1.0  # espérance requise = thr_mult × coût d'un côté du marché
    vol_target: float = 0.10  # volatilité annuelle visée, sans levier
    max_leverage: float = 1.0
    min_rows: int = 500
    seed: int = 0

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind doit valoir l'un de {KINDS}")
        self.label()  # valide horizon, délai et prix d'exécution

    def label(self) -> LabelSpec:
        return LabelSpec(self.horizon, self.delay_bars, self.exec_price)


def make_estimator(kind: str, params: dict, seed: int = 0):
    if kind == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=params["C"], max_iter=1000))
    return HistGradientBoostingClassifier(
        max_depth=params["max_depth"], max_iter=params["max_iter"], learning_rate=0.05, min_samples_leaf=60,
        l2_regularization=2.0, early_stopping=False, random_state=seed,
    )


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def chrono_cv_logloss(X: np.ndarray, y: np.ndarray, kind: str, params: dict, seed: int, purge: int, n_splits: int = 4) -> float:
    """Log-loss moyen en validation chronologique (le test est toujours postérieur à l'apprentissage, avec purge)."""
    losses = []
    for tr, te in TimeSeriesSplit(n_splits=n_splits, gap=purge).split(X):
        if len(np.unique(y[tr])) < 2:
            continue
        model = make_estimator(kind, params, seed).fit(X[tr], y[tr])
        losses.append(_logloss(y[te], model.predict_proba(X[te])[:, 1]))
    if not losses:
        raise InsufficientDataError("validation chronologique interne impossible (trop peu d'observations)")
    return float(np.mean(losses))


def train_model(dataset: Dataset, spec: ModelSpec, cutoff_pos: int | None = None) -> tuple[dict, dict]:
    """Entraîne un modèle avec les seules données jusqu'à la position `cutoff_pos` (incluse).

    Retourne `(artefact, rapport)` : l'artefact (objets sklearn + tableaux numpy, rien d'autre) est ce que le moteur de
    prédiction rechargera ; le rapport (JSON) est ce que le registre de modèles conserve.
    """
    n_all = len(dataset.bars)
    cutoff_pos = n_all - 1 if cutoff_pos is None else int(cutoff_pos)
    if not 0 <= cutoff_pos < n_all:
        raise ValueError("cutoff_pos hors des données")
    head = dataset.bars.iloc[: cutoff_pos + 1]  # le futur n'existe pas pour l'entraînement
    label, market = spec.label(), dataset.market

    feats = make_features(head, market)
    cols = feature_columns(feats)
    X, vol = feats[cols], feats["vol_ewma"]
    lab = make_labels(head, label, vol)
    ok = valid_rows(X) & lab["up"].notna().to_numpy() & np.isfinite(lab["z"].to_numpy(float))
    rows = np.flatnonzero(ok)
    if spec.window is not None:
        rows = rows[-spec.window:]
    if len(rows) < spec.min_rows:
        raise InsufficientDataError(f"{len(rows)} ligne(s) étiquetée(s) < minimum {spec.min_rows}")
    Xv = X.to_numpy(float)[rows]
    y = lab["up"].to_numpy(float)[rows]
    z = lab["z"].to_numpy(float)[rows]
    base_rate = float(y.mean())
    if not 0.05 <= base_rate <= 0.95:
        raise InsufficientDataError(f"classes trop déséquilibrées (part de hausses : {base_rate:.1%})")
    if rows[-1] > last_labelled_row(cutoff_pos, label):  # garde-fou : jamais d'étiquette inconnue à la coupure
        raise AssertionError("étiquette non encore connue utilisée à l'entraînement")

    cv_table: list[dict] = []
    best = dict(DEFAULT_PARAMS[spec.kind])
    if spec.tune:
        for params in GRIDS[spec.kind]:
            cv_table.append({"params": dict(params), "cv_logloss": chrono_cv_logloss(Xv, y, spec.kind, params, spec.seed, label.purge)})
        best = dict(min(cv_table, key=lambda r: r["cv_logloss"])["params"])
    estimator = make_estimator(spec.kind, best, spec.seed).fit(Xv, y)
    if [float(c) for c in estimator.classes_] != [0.0, 1.0]:
        raise AssertionError("classes inattendues")

    gains, losses = z[z > 0], -z[z < 0]
    info = {
        "market": market.name, "symbol": dataset.symbol,
        "train_start": bars_ts(head, rows[0]), "train_last_label_row": bars_ts(head, rows[-1]),
        "cutoff": bars_ts(head, cutoff_pos), "cutoff_pos": int(cutoff_pos), "n_rows": int(len(rows)),
        "data_hash": data_fingerprint(head), "code_version": code_fingerprint(),
    }
    artifact = {
        "schema_version": 1, "kind": spec.kind, "params": best, "estimator": estimator,
        "feature_columns": cols, "schema_hash": schema_hash(cols, label), "label": label.as_dict(),
        "base_rate": base_rate,
        "gain_z": float(gains.mean()) if len(gains) else 0.0,  # G : gain moyen (unités de volatilité) quand le rendement est > 0
        "loss_z": float(losses.mean()) if len(losses) else 0.0,  # L : perte moyenne (valeur positive) quand il est < 0
        "decision": {"thr_mult": spec.thr_mult, "vol_target": spec.vol_target, "max_leverage": spec.max_leverage},
        "reference": {"columns": cols, "values": Xv[-REFERENCE_ROWS:].astype(np.float32)},
        "train": info,
    }
    report = {
        "key": model_key(market.name, dataset.symbol, label), "spec": _spec_dict(spec), "kind": spec.kind, "params": best,
        "cv": cv_table, "base_rate": base_rate, "gain_z": artifact["gain_z"], "loss_z": artifact["loss_z"],
        "feature_columns": cols, "schema_hash": artifact["schema_hash"], "label": label.as_dict(),
        "decision": artifact["decision"], "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **info,
    }
    return artifact, report


def bars_ts(bars: pd.DataFrame, pos: int) -> str:
    return pd.Timestamp(bars.index[int(pos)]).isoformat()


def _spec_dict(spec: ModelSpec) -> dict:
    return {k: getattr(spec, k) for k in spec.__dataclass_fields__}
