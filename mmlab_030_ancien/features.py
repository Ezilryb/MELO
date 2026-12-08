"""Variables explicatives causales, modélisation de la volatilité et détection de régimes.

Règle d'or : la valeur d'une variable à la barre t ne dépend QUE des données jusqu'à la clôture
de t. `causality_audit` le vérifie automatiquement en tronquant le futur.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.mixture import GaussianMixture

from .markets import MarketSpec


# ---------------------------------------------------------------------------
# Volatilité
# ---------------------------------------------------------------------------
def ewma_vol(returns: pd.Series, lam: float = 0.94, min_periods: int = 20) -> pd.Series:
    """Volatilité EWMA (RiskMetrics) par barre ; la valeur en t n'utilise que les rendements jusqu'à t."""
    var = (returns**2).ewm(alpha=1.0 - lam, adjust=False, min_periods=min_periods).mean()
    return np.sqrt(var)


@dataclass
class GARCH11:
    """GARCH(1,1) à variance ciblée, estimé par maximum de vraisemblance gaussien.

    Les paramètres sont estimés sur une fenêtre d'apprentissage, puis FIGÉS : `forecast_vol`
    filtre ensuite les données suivantes sans les réutiliser pour l'estimation.
    """

    omega: float = np.nan
    alpha: float = np.nan
    beta: float = np.nan
    mean: float = 0.0
    scale: float = 100.0  # estimation en % pour un meilleur conditionnement numérique

    @staticmethod
    def _variance_path(r2: np.ndarray, omega: float, alpha: float, beta: float, h0: float) -> np.ndarray:
        h = np.empty(len(r2) + 1)
        h[0] = h0
        for t in range(len(r2)):
            h[t + 1] = omega + alpha * r2[t] + beta * h[t]
        return h

    def fit(self, returns) -> "GARCH11":
        r = np.asarray(returns, dtype=float)
        r = r[np.isfinite(r)]
        if len(r) < 250:
            raise ValueError("GARCH : au moins 250 observations sont nécessaires")
        self.mean = float(r.mean())
        x = (r - self.mean) * self.scale
        v, r2 = float(x.var()), x**2

        def nll(p):
            persistence, frac = p
            a, b = persistence * frac, persistence * (1.0 - frac)
            h = np.maximum(self._variance_path(r2, v * (1.0 - persistence), a, b, v)[:-1], 1e-10)
            return 0.5 * float(np.sum(np.log(h) + r2 / h))

        best = None
        for p0 in ((0.97, 0.10), (0.90, 0.20), (0.99, 0.05)):
            res = minimize(nll, p0, method="L-BFGS-B", bounds=[(0.05, 0.9995), (0.001, 0.7)])
            if best is None or res.fun < best.fun:
                best = res
        persistence, frac = best.x
        self.alpha = float(persistence * frac)
        self.beta = float(persistence * (1.0 - frac))
        self.omega = float(v * (1.0 - persistence) / self.scale**2)
        return self

    def forecast_vol(self, returns: pd.Series) -> pd.Series:
        """Volatilité prévue pour la barre t+1, avec l'information jusqu'à t incluse."""
        x = (returns.to_numpy(dtype=float) - self.mean) * self.scale
        r2 = np.where(np.isfinite(x), x**2, 0.0)
        omega_s = self.omega * self.scale**2
        h = self._variance_path(r2, omega_s, self.alpha, self.beta, omega_s / (1.0 - self.alpha - self.beta))
        return pd.Series(np.sqrt(h[1:]) / self.scale, index=returns.index)


def qlike_losses(returns: pd.Series, forecasts: dict[str, pd.Series], start: int) -> dict[str, float]:
    """Perte QLIKE (plus bas = meilleur) des prévisions de volatilité de la barre suivante,
    évaluée hors échantillon à partir de la position `start`."""
    realized = returns.shift(-1) ** 2 + 1e-14
    out = {}
    for name, vol in forecasts.items():
        h = vol**2
        ok = realized.notna() & h.notna() & (h > 0)
        ok.iloc[:start] = False
        ratio = realized[ok] / h[ok]
        out[name] = float((ratio - np.log(ratio) - 1.0).mean())
    return out


# ---------------------------------------------------------------------------
# Régimes de marché
# ---------------------------------------------------------------------------
class VolRegimeDetector:
    """Régimes de volatilité par mélange gaussien sur log(volatilité).

    `fit` ne doit recevoir QUE des données d'apprentissage ; `predict` classe chaque barre avec
    sa seule valeur courante (aucun lissage, donc aucune information du futur).
    Le régime 0 est le plus calme.
    """

    def __init__(self, n_regimes: int = 2, seed: int = 0):
        self.n_regimes, self.seed = n_regimes, seed
        self.gm: GaussianMixture | None = None
        self._rank: np.ndarray | None = None

    def fit(self, vol: pd.Series) -> "VolRegimeDetector":
        x = np.log(vol.dropna().clip(lower=1e-8)).to_numpy().reshape(-1, 1)
        self.gm = GaussianMixture(self.n_regimes, covariance_type="full", n_init=3, random_state=self.seed).fit(x)
        order = np.argsort(self.gm.means_.ravel())
        self._rank = np.empty(self.n_regimes, dtype=int)
        self._rank[order] = np.arange(self.n_regimes)
        return self

    def predict(self, vol: pd.Series) -> pd.Series:
        out = pd.Series(np.nan, index=vol.index)
        ok = vol.notna()
        if ok.any():
            x = np.log(vol[ok].clip(lower=1e-8)).to_numpy().reshape(-1, 1)
            out.loc[ok] = self._rank[self.gm.predict(x)]
        return out


# ---------------------------------------------------------------------------
# Variables explicatives
# ---------------------------------------------------------------------------
def build_features(bars: pd.DataFrame, market: MarketSpec) -> pd.DataFrame:
    """Variables causales (calculées avec les données jusqu'à la clôture de chaque barre)."""
    close = bars["close"]
    lc = np.log(close)
    lr = lc.diff()
    vol = ewma_vol(lr)
    f = pd.DataFrame(index=bars.index)
    f["vol_ewma"] = vol  # sert au dimensionnement ; exclue des variables d'apprentissage
    f["log_vol"] = np.log(vol)
    for k in (1, 5, 20, 60):
        f[f"mom_{k}"] = lc.diff(k) / (vol * np.sqrt(k))  # rendement passé exprimé en écarts-types
    f["vol_ratio"] = ewma_vol(lr, 0.80) / vol
    f["z20"] = (close - close.rolling(20).mean()) / close.rolling(20).std()
    f["dist_hi60"] = close / close.rolling(60).max() - 1.0
    rng = ((bars["high"] - bars["low"]) / close).ewm(alpha=0.06, adjust=False, min_periods=20).mean()
    f["range_ratio"] = rng / vol
    if "volume" in bars and bars["volume"].notna().any() and (bars["volume"] > 0).mean() > 0.5:
        lv = np.log1p(bars["volume"])
        f["volume_z"] = (lv - lv.rolling(60).mean()) / lv.rolling(60).std()
    f = pd.concat([f, market.extra_features(bars)], axis=1)
    return f.replace([np.inf, -np.inf], np.nan)


def causality_audit(
    feature_fn: Callable[[pd.DataFrame], pd.DataFrame],
    bars: pd.DataFrame,
    n_cuts: int = 6,
    min_len: int = 300,
    seed: int = 0,
) -> list[str]:
    """Audit anti-fuite : retourne les colonnes dont la valeur en t CHANGE quand on retire le futur.

    Une variable causale est identique, à chaque date, qu'on la calcule sur toute la série ou
    sur la série tronquée à cette date. Liste vide = aucune fuite détectée par ce test.
    """
    full = feature_fn(bars)
    rng = np.random.default_rng(seed)
    cuts = rng.integers(min_len, len(bars) - 5, size=n_cuts)
    bad: set[str] = set()
    for c in cuts:
        part = feature_fn(bars.iloc[:c])
        for col in full.columns:
            if col not in part.columns:
                bad.add(col)
                continue
            x, y = full[col].iloc[:c].to_numpy(float), part[col].to_numpy(float)
            if not np.allclose(x, y, rtol=1e-7, atol=1e-9, equal_nan=True):
                bad.add(col)
    return sorted(bad)
