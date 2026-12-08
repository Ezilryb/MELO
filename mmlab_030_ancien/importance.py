"""Importance des variables et sa stabilité.

Premier des trois systèmes de poids (variables / modèles / actifs) : combien chaque variable compte-t-elle DANS un modèle ?

* importance par PERMUTATION : hausse de la log-loss hors échantillon quand on mélange une variable (casse sa relation avec
  la cible sans toucher à sa distribution). Une importance proche de zéro, ou qui change de signe d'un pli à l'autre, signale
  une variable sans valeur démontrée ;
* coefficients STANDARDISÉS pour la régression logistique (signe et grandeur, variables mises à la même échelle) ;
* STABILITÉ : corrélation de rang entre plis et part des plis où l'importance est positive. Une variable « importante » dans un
  seul pli n'est pas un facteur : c'est du bruit qui a eu de la chance.

L'importance décrit le comportement du MODÈLE, pas une relation causale avec le marché.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from .calibration import log_loss_vec


def permutation_importance(predict_proba, X: np.ndarray, y: np.ndarray, columns: list[str], n_repeats: int = 3, seed: int = 0) -> dict:
    """Hausse moyenne de la log-loss quand chaque colonne est permutée (positif : la variable aide le modèle)."""
    rng = np.random.default_rng(seed)
    base = float(log_loss_vec(predict_proba(X), y).mean())
    out = {}
    for j, c in enumerate(columns):
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            deltas.append(float(log_loss_vec(predict_proba(Xp), y).mean()) - base)
        out[c] = float(np.mean(deltas))
    return out


def standardized_coefficients(estimator, columns: list[str]) -> dict | None:
    """Coefficients d'une régression logistique appliquée à des variables standardisées (pipeline StandardScaler → LogisticRegression)."""
    try:
        lr = estimator[-1]
        return {c: float(v) for c, v in zip(columns, np.ravel(lr.coef_))}
    except Exception:
        return None


def importance_stability(per_fold: list[dict]) -> dict:
    """Résumé de l'importance par variable sur les plis : moyenne, écart-type, part de plis positifs et stabilité du classement."""
    if not per_fold:
        return {"n_folds": 0}
    cols = list(per_fold[0])
    M = np.array([[f[c] for c in cols] for f in per_fold])
    ranks_corr = []
    for i in range(len(per_fold) - 1):
        if np.std(M[i]) > 0 and np.std(M[i + 1]) > 0:
            r = spearmanr(M[i], M[i + 1]).statistic
            if np.isfinite(r):
                ranks_corr.append(float(r))
    rows = [{"feature": c, "mean": float(M[:, j].mean()), "std": float(M[:, j].std()), "share_positive": float((M[:, j] > 0).mean())} for j, c in enumerate(cols)]
    rows.sort(key=lambda r: -r["mean"])
    consistent = [r["feature"] for r in rows if r["share_positive"] >= 0.8 and r["mean"] > 0]
    return {"n_folds": len(per_fold), "features": rows, "rank_correlation_between_folds": float(np.mean(ranks_corr)) if ranks_corr else float("nan"),
            "consistently_useful": consistent, "note": "importance = hausse de la log-loss hors échantillon à la permutation ; décrit le modèle, pas une causalité"}
