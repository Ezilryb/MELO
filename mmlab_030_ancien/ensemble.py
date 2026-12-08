"""Ensemble de modèles : moyenne simple, empilement (stacking) à poids appris HORS PLI, mesure de stabilité des poids.

Trois systèmes de poids, qui ne doivent jamais être confondus :
  1. poids des VARIABLES   : importance/coefficients à l'intérieur d'un modèle (voir `importance.py`) ;
  2. poids des MODÈLES     : ce module — combien chaque modèle compte dans la probabilité finale ;
  3. poids des ACTIFS      : allocation de portefeuille (voir `portfolio_simulator.py`).

Règles de l'empilement :
  * le méta-modèle n'apprend QUE sur des prédictions hors pli (chaque prédiction vient d'un modèle entraîné sur des données
    antérieures à sa date) — jamais sur des prédictions en échantillon ;
  * les poids du pli k n'utilisent que les plis < k, privés des lignes dont le label n'est pas encore connu au début du pli k ;
  * poids = combinaison CONVEXE (positifs, somme 1) des logits calibrés, rappelée vers l'égalité par une pénalité L2 : peu de
    liberté, donc peu de sur-ajustement ;
  * l'ensemble n'est conservé que s'il fait mieux, hors échantillon et après coûts, que la moyenne simple ET que le meilleur
    modèle seul (décidé dans `protocol.py`) ; les poids sont suivis dans le temps (stabilité).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .calibration import EPS, logit, sigmoid


def convex_weights(P: np.ndarray, y: np.ndarray, shrink: float = 0.5) -> np.ndarray:
    """Poids w >= 0, Σw = 1 minimisant la log-loss de σ(P·w) + shrink·‖w − 1/K‖².

    P : (n, K) logits des probabilités calibrées hors pli ; y : (n,) 0/1. `shrink` rappelle vers l'égalité (plus c'est grand,
    plus l'ensemble ressemble à la moyenne simple). Retourne la moyenne simple si l'optimisation échoue ou si n est trop petit.
    """
    n, K = P.shape
    u = np.full(K, 1.0 / K)
    if K == 1 or n < 100 or len(np.unique(y)) < 2:
        return u

    def f(w):
        p = np.clip(sigmoid(P @ w), EPS, 1 - EPS)
        ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        g = P.T @ (p - y) / n + 2.0 * shrink * (w - u)
        return ll + shrink * float(np.sum((w - u) ** 2)), g

    res = minimize(f, u, jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * K, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(K)}],
                   options={"maxiter": 100, "ftol": 1e-10})
    w = np.clip(res.x, 0.0, None) if res.success else u
    return w / w.sum() if w.sum() > 0 else u


def combine(p_list: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Probabilité de l'ensemble : moyenne pondérée des LOGITS (puis σ). Poids égaux : moyenne simple."""
    Z = np.column_stack([logit(p) for p in p_list])
    return np.clip(sigmoid(Z @ np.asarray(weights, dtype=float)), EPS, 1 - EPS)


def stacked_oof(p_cal: dict[str, np.ndarray], y: np.ndarray, fold_of: np.ndarray, fold_start: dict[int, int], purge: int,
                kinds: list[str], shrink: float = 0.5) -> dict:
    """Prédictions d'ensemble HORS PLI de chaque pli, et historique des poids.

    p_cal[kind] : tableau (n_barres,) de probabilités calibrées hors pli (NaN hors évaluation) ; y : (n_barres,) 0/1 ou NaN ;
    fold_of : (n_barres,) numéro de pli de chaque ligne évaluée (0 sinon) ; fold_start[k] : position de la 1re décision du pli k.

    Pour le pli k >= 2, les poids sont appris sur les lignes des plis < k dont le label est connu avant fold_start[k]
    (position + purge <= début). Le pli 1 utilise des poids égaux (aucune prédiction hors pli antérieure n'existe).
    Retourne {"avg": tableau, "stack": tableau, "weights": [{"fold": k, "w": {...}, "n": int}...], "final_weights": {...}}.
    """
    n = len(y)
    K = len(kinds)
    Z = np.column_stack([logit(np.where(np.isfinite(p_cal[k]), p_cal[k], 0.5)) for k in kinds])
    pos = np.arange(n)
    folds = sorted(int(f) for f in np.unique(fold_of) if f > 0)
    avg = np.full(n, np.nan)
    stack = np.full(n, np.nan)
    hist = []
    u = np.full(K, 1.0 / K)
    for k in folds:
        rows = np.flatnonzero(fold_of == k)
        avg[rows] = np.clip(sigmoid(Z[rows] @ u), EPS, 1 - EPS)
        if k == folds[0]:
            w, m = u, 0
        else:
            prior = np.flatnonzero((fold_of > 0) & (fold_of < k) & (pos + purge <= fold_start[k]) & np.isfinite(y))
            w, m = convex_weights(Z[prior], y[prior], shrink), len(prior)
        stack[rows] = np.clip(sigmoid(Z[rows] @ w), EPS, 1 - EPS)
        hist.append({"fold": k, "w": {kind: float(w[i]) for i, kind in enumerate(kinds)}, "n": int(m)})
    allrows = np.flatnonzero((fold_of > 0) & np.isfinite(y))
    wf = convex_weights(Z[allrows], y[allrows], shrink) if len(allrows) else u
    return {"avg": avg, "stack": stack, "weights": hist, "final_weights": {kind: float(wf[i]) for i, kind in enumerate(kinds)}}


def weight_stability(history: list[dict], max_std: float = 0.20, max_jump: float = 0.35) -> dict:
    """Stabilité des poids de modèles d'un pli à l'autre.

    Instable si l'écart-type d'un poids dépasse `max_std` ou si un poids saute de plus de `max_jump` entre deux plis
    consécutifs : un tel ensemble s'adapte au bruit et ne doit pas être préféré à la moyenne simple.
    """
    fits = [h for h in history if h["n"] > 0]  # le pli 1 (poids égaux imposés) n'est pas un apprentissage
    if len(fits) < 2:
        return {"n_fits": len(fits), "stable": None, "note": "moins de 2 apprentissages de poids : stabilité non mesurable"}
    kinds = list(fits[0]["w"])
    W = np.array([[h["w"][k] for k in kinds] for h in fits])
    jumps = np.abs(np.diff(W, axis=0)).max(axis=1) if len(W) > 1 else np.zeros(1)
    return {"n_fits": len(fits), "kinds": kinds, "mean": dict(zip(kinds, W.mean(axis=0).round(4).tolist())), "std": dict(zip(kinds, W.std(axis=0).round(4).tolist())),
            "min": dict(zip(kinds, W.min(axis=0).round(4).tolist())), "max": dict(zip(kinds, W.max(axis=0).round(4).tolist())),
            "max_jump": float(jumps.max()), "stable": bool(W.std(axis=0).max() <= max_std and jumps.max() <= max_jump)}
