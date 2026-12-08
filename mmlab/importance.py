"""Importance des variables par permutation (hors échantillon) : de combien l'AUC baisse-t-elle quand une variable est brouillée ?

Mesure descriptive, jamais une preuve : une variable « importante » pour un modèle sans avantage démontré n'est pas un signal.
"""
from __future__ import annotations

import numpy as np

from .calibration import roc_auc


def permutation_importance(model, selected: str, arrays: dict, rows: np.ndarray, n: int = 6000, repeats: int = 2, seed: int = 0, top: int = 12) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = np.asarray(rows)
    if len(rows) > n:
        rows = np.sort(rng.choice(rows, size=n, replace=False))
    X, y = arrays["X"][rows], arrays["up"][rows]
    if len(np.unique(y)) < 2 or len(rows) < 200:
        return []
    base = roc_auc(model.predict(X)["cal"][selected], y)
    out = []
    for j, name in enumerate(arrays["feature_names"]):
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            drops.append(base - roc_auc(model.predict(Xp)["cal"][selected], y))
        out.append({"feature": name, "mean": float(np.mean(drops)), "std": float(np.std(drops))})
    return sorted(out, key=lambda r: -abs(r["mean"]))[:top]
