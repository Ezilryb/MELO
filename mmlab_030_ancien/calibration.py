"""Calibration des probabilités et mesures de fiabilité.

Deux propriétés distinctes d'une probabilité de hausse p :

* DISCRIMINATION : p classe-t-elle les observations (hausses avant baisses) ? → ROC-AUC, PR-AUC. Une transformation monotone
  de p ne la change pas : l'AUC ne dit RIEN de la valeur numérique des probabilités.
* CALIBRATION : parmi les jours où p ≈ 60 %, observe-t-on ≈ 60 % de hausses ? → courbe de fiabilité, Brier, log-loss,
  pente et ordonnée de calibration, comparées à la fréquence de hausse connue à la date de décision.

Un modèle peut avoir une AUC > 0,5 et des probabilités très mal calibrées (trop extrêmes) : c'est pourquoi les deux sont
rapportées séparément et qu'aucune ne suffit seule à promouvoir un modèle.

La calibration est APPRISE sur une fenêtre distincte de l'entraînement (voir `validation.Fold.cal_rows`), puis figée.
Par défaut : Platt (sigmoïde) sur le score standardisé, avec une régularisation L2 modérée de la pente ; isotonique seulement
si la fenêtre de calibration est grande (l'isotonique sur-ajuste vite). Les courbes de fiabilité indiquent l'effectif de
chaque tranche et marquent les tranches trop peu fournies pour être interprétées.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .stats import bootstrap_mean_pvalue, stationary_bootstrap_indices

EPS = 1e-6
ISOTONIC_MIN_OBS = 2000  # en dessous, l'isotonique est refusé (sur-ajustement)


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -30.0, 30.0)))


def newton_logistic_1d(x: np.ndarray, y: np.ndarray, l2: float = 0.0, iters: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Régression logistique à un régresseur, par Newton-Raphson, VECTORISÉE : x, y de forme (..., n) → (ordonnée, pente) de forme (...).

    La pente est pénalisée par `l2`·pente²/2 ; l'ordonnée ne l'est pas. Sert à Platt et aux intervalles bootstrap de la pente.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    a = np.zeros(x.shape[:-1])
    b = np.zeros(x.shape[:-1])
    for _ in range(iters):
        p = sigmoid(a[..., None] + b[..., None] * x)
        w = p * (1.0 - p) + 1e-9
        ga, gb = np.sum(y - p, axis=-1), np.sum((y - p) * x, axis=-1) - l2 * b
        haa, hab, hbb = np.sum(w, axis=-1), np.sum(w * x, axis=-1), np.sum(w * x * x, axis=-1) + l2
        det = haa * hbb - hab * hab
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        a, b = a + np.clip(da, -5, 5), b + np.clip(db, -5, 5)
    return a, b


class IdentityCalibrator:
    method = "identity"

    def fit(self, p, y):
        return self

    def predict(self, p) -> np.ndarray:
        return np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)

    def describe(self) -> dict:
        return {"method": "identity"}


class PlattCalibrator:
    """Sigmoïde sur le score standardisé : p_cal = σ(a + b·(logit(p) − μ)/s). μ et s sont ceux de la fenêtre de calibration."""

    method = "platt"

    def __init__(self, l2: float = 1.0):
        self.l2 = l2
        self.mu = 0.0
        self.sd = 1.0
        self.a = 0.0
        self.b = 1.0
        self.n_fit = 0

    def fit(self, p, y):
        z = logit(p)
        y = np.asarray(y, dtype=float)
        self.mu, self.sd = float(z.mean()), float(z.std()) or 1.0
        a, b = newton_logistic_1d(((z - self.mu) / self.sd)[None, :], y[None, :], self.l2)
        self.a, self.b, self.n_fit = float(a[0]), float(b[0]), int(len(z))
        return self

    def predict(self, p) -> np.ndarray:
        return np.clip(sigmoid(self.a + self.b * (logit(p) - self.mu) / self.sd), EPS, 1.0 - EPS)

    def describe(self) -> dict:
        return {"method": "platt", "intercept": self.a, "slope_on_standardized_logit": self.b, "mu": self.mu, "sd": self.sd, "n_fit": self.n_fit, "l2": self.l2}


class IsotonicCalibrator:
    method = "isotonic"

    def __init__(self):
        from sklearn.isotonic import IsotonicRegression

        self.iso = IsotonicRegression(y_min=EPS, y_max=1.0 - EPS, out_of_bounds="clip")
        self.n_fit = 0

    def fit(self, p, y):
        self.iso.fit(np.asarray(p, dtype=float), np.asarray(y, dtype=float))
        self.n_fit = int(len(p))
        return self

    def predict(self, p) -> np.ndarray:
        return np.clip(self.iso.predict(np.asarray(p, dtype=float)), EPS, 1.0 - EPS)

    def describe(self) -> dict:
        return {"method": "isotonic", "n_fit": self.n_fit}


def fit_calibrator(p, y, method: str = "platt", min_obs: int = 60):
    """Ajuste un calibrateur sur (p, y) de la fenêtre de calibration. Retourne (calibrateur, avertissements).

    Repli sur l'identité (avec avertissement) si la fenêtre est trop courte ou ne contient qu'une classe.
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    warns = []
    if len(p) < min_obs or len(np.unique(y)) < 2:
        return IdentityCalibrator(), [f"calibration impossible ({len(p)} observations) : probabilités brutes conservées"]
    if method == "isotonic" and len(p) < ISOTONIC_MIN_OBS:
        warns.append(f"isotonique refusé ({len(p)} < {ISOTONIC_MIN_OBS} observations) : Platt utilisé")
        method = "platt"
    if method == "identity":
        return IdentityCalibrator(), warns
    cal = IsotonicCalibrator() if method == "isotonic" else PlattCalibrator()
    return cal.fit(p, y), warns


# ---------------------------------------------------------------------------
# Mesures
# ---------------------------------------------------------------------------
def roc_auc(p, y) -> float:
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    n1 = float(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pr_auc(p, y) -> float:
    """Aire sous la courbe précision-rappel (précision moyenne). À comparer à la fréquence de hausse (référence d'un modèle sans information)."""
    from sklearn.metrics import average_precision_score

    y = np.asarray(y, dtype=float)
    return float(average_precision_score(y, np.asarray(p, dtype=float))) if 0 < y.sum() < len(y) else float("nan")


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def log_loss_vec(p, y) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def reliability_table(p, y, n_bins: int = 10, min_per_bin: int = 30) -> list[dict]:
    """Courbe de fiabilité par tranches d'EFFECTIF ÉGAL, avec l'effectif de chaque tranche.

    Une tranche de moins de `min_per_bin` observations est marquée `reliable=False` : à ne pas interpréter.
    Intervalle de Wilson (95 %) de la fréquence observée.
    """
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    if len(p) < 2:
        return []
    order = np.argsort(p, kind="stable")
    out = []
    for k, idx in enumerate(np.array_split(order, max(1, min(n_bins, len(p) // 2)))):
        if len(idx) == 0:
            continue
        n = len(idx)
        f, pm = float(y[idx].mean()), float(p[idx].mean())
        z = 1.96
        den = 1 + z * z / n
        c = (f + z * z / (2 * n)) / den
        h = z * np.sqrt(f * (1 - f) / n + z * z / (4 * n * n)) / den
        out.append({"bin": k, "n": int(n), "p_mean": pm, "freq_up": f, "ci_low": float(max(0.0, c - h)), "ci_high": float(min(1.0, c + h)), "reliable": bool(n >= min_per_bin)})
    return out


def expected_calibration_error(table: list[dict]) -> tuple[float, int]:
    """ECE sur les seules tranches fiables ; retourne (ECE, nombre de tranches fiables)."""
    rel = [t for t in table if t["reliable"]]
    tot = sum(t["n"] for t in rel)
    if tot == 0:
        return float("nan"), 0
    return float(sum(t["n"] * abs(t["p_mean"] - t["freq_up"]) for t in rel) / tot), len(rel)


def calibration_slope(p, y, n_boot: int = 300, mean_block: float = 10, seed: int = 0, ci: float = 0.95) -> dict:
    """Pente et ordonnée de calibration (régression logistique de y sur logit(p)) avec intervalle bootstrap par blocs.

    Pente = 1 et ordonnée = 0 : calibration parfaite. Pente < 1 : probabilités trop extrêmes (sur-confiance). Pente <= 0 :
    les probabilités n'ont aucune valeur informative. L'intervalle est large quand le signal est faible : c'est normal.
    """
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    n = len(p)
    if n < 60 or len(np.unique(y)) < 2:
        return {"n": int(n), "slope": float("nan"), "intercept": float("nan"), "slope_ci": [float("nan")] * 2}
    z = logit(p)
    sd = float(z.std())
    if sd < 1e-9:  # score constant : aucune information
        return {"n": int(n), "slope": 0.0, "intercept": float(logit(y.mean())), "slope_ci": [0.0, 0.0], "constant_score": True}
    a, b = newton_logistic_1d(z[None, :], y[None, :], l2=1e-6)
    if n_boot <= 0:  # intervalle non demandé (diagnostic rapide)
        return {"n": int(n), "slope": float(b[0]), "intercept": float(a[0]), "slope_ci": [float("nan")] * 2}
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(n, n_boot, mean_block, rng)
    ab, bb = newton_logistic_1d(z[idx], y[idx], l2=1e-6)
    lo, hi = np.quantile(bb, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"n": int(n), "slope": float(b[0]), "intercept": float(a[0]), "slope_ci": [float(lo), float(hi)]}


def calibration_report(p, y, benchmark, n_bins: int = 10, min_per_bin: int = 30, n_boot: int = 500, mean_block: float = 10, seed: int = 0,
                       slope_boot: int = 300) -> dict:
    """Discrimination, calibration et comparaison à la fréquence de hausse connue à la date de décision (`benchmark`).

    Tests bootstrap par blocs sur la différence de perte (modèle − référence) :
      * `p_better` : H1 « le modèle fait MOINS d'erreur que la référence » ;
      * `p_worse`  : H1 « le modèle fait PLUS d'erreur que la référence ».
    Un gain de log-loss démontré est difficile avec un signal faible ; l'absence de dégradation démontrée l'est moins.
    """
    p, y, b = np.asarray(p, dtype=float), np.asarray(y, dtype=float), np.asarray(benchmark, dtype=float)
    ok = np.isfinite(p) & np.isfinite(y) & np.isfinite(b)
    p, y, b = p[ok], y[ok], np.clip(b[ok], EPS, 1.0 - EPS)
    n = len(p)
    if n < 30:
        return {"n": int(n), "note": "moins de 30 observations : aucune mesure"}
    table = reliability_table(p, y, n_bins, min_per_bin)
    ece, n_rel = expected_calibration_error(table)
    d_ll = log_loss_vec(p, y) - log_loss_vec(b, y)
    d_br = (p - y) ** 2 - (b - y) ** 2
    return {
        "n": int(n), "base_rate_realised": float(y.mean()), "p_mean": float(p.mean()),
        "discrimination": {"roc_auc": roc_auc(p, y), "pr_auc": pr_auc(p, y), "pr_auc_reference": float(y.mean())},
        "calibration": {
            "brier": brier(p, y), "brier_benchmark": brier(b, y), "brier_skill": float(1.0 - brier(p, y) / brier(b, y)),
            "log_loss": float(log_loss_vec(p, y).mean()), "log_loss_benchmark": float(log_loss_vec(b, y).mean()),
            "log_loss_gain": float(-d_ll.mean()),  # > 0 : le modèle fait mieux que la référence
            "ece": ece, "ece_reliable_bins": n_rel, "in_the_large": float(p.mean() - y.mean()),
            "slope": calibration_slope(p, y, n_boot=slope_boot, mean_block=mean_block, seed=seed), "reliability": table,
            "p_better": bootstrap_mean_pvalue(d_ll, "less", n_boot, mean_block, seed)["p_value"],
            "p_worse": bootstrap_mean_pvalue(d_ll, "greater", n_boot, mean_block, seed)["p_value"],
            "brier_p_better": bootstrap_mean_pvalue(d_br, "less", n_boot, mean_block, seed)["p_value"],
        },
        "warnings": ([f"{sum(not t['reliable'] for t in table)} tranche(s) de fiabilité avec moins de {min_per_bin} observations : à ne pas interpréter"]
                     if any(not t["reliable"] for t in table) else []),
    }
