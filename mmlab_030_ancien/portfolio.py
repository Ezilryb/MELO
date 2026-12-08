"""Relations entre actifs, modèle factoriel statistique et portefeuilles multi-marchés.

Les marchés n'ont pas le même calendrier (crypto 7j/7, autres 5j/7) : les comparaisons et les
portefeuilles sont calculés sur une GRILLE COMMUNE (jours ouvrés). Les rendements d'un marché continu
sont composés entre deux dates de la grille, jamais supprimés.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

from .backtest import ExecutionModel, run_backtest
from .data import Dataset
from .features import build_features
from .models import Context


# ---------------------------------------------------------------------------
# Grille commune
# ---------------------------------------------------------------------------
def common_grid(datasets: dict[str, Dataset]) -> pd.DatetimeIndex:
    """Dates communes aux marchés à calendrier « jours ouvrés » (les marchés continus s'y alignent)."""
    weekday = [d.bars.index for d in datasets.values() if d.market.calendar == "weekdays"]
    grid = weekday[0]
    for idx in weekday[1:]:
        grid = grid.intersection(idx)
    return grid


def grid_returns(datasets: dict[str, Dataset], grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Rendements clôture à clôture sur la grille commune (week-ends de la crypto composés)."""
    closes = pd.DataFrame({k: d.bars["close"].reindex(grid, method="ffill") for k, d in datasets.items()})
    return closes / closes.shift(1) - 1.0


def compound_to_grid(r: pd.Series, grid: pd.DatetimeIndex) -> pd.Series:
    """Compose des rendements de barre dans la barre de grille qui les contient (début de période)."""
    pos = grid.searchsorted(r.index, side="right") - 1
    ok = pos >= 0
    s = pd.Series(np.log1p(r.to_numpy()[ok])).groupby(pos[ok]).sum()
    out = np.zeros(len(grid))
    out[s.index.to_numpy()] = s.to_numpy()
    return pd.Series(np.expm1(out), index=grid)


# ---------------------------------------------------------------------------
# Relations entre actifs
# ---------------------------------------------------------------------------
def avg_pairwise_corr(rets: pd.DataFrame) -> float:
    c = rets.corr().to_numpy()
    n = len(c)
    return float((c.sum() - n) / (n * (n - 1))) if n > 1 else float("nan")


def correlation_by_regime(rets: pd.DataFrame, regime: pd.Series) -> dict:
    """Corrélations moyennes en régime calme (0) et en régime de stress (1) : la diversification
    est-elle toujours là quand on en a besoin ?"""
    reg = regime.reindex(rets.index)
    out = {}
    for k, label in ((0, "calme"), (1, "stress")):
        sub = rets[reg == k].dropna()
        out[label] = {"barres": len(sub), "corr_moyenne": avg_pairwise_corr(sub) if len(sub) > 30 else float("nan")}
    return out


def pca_factors(rets: pd.DataFrame, n_factors: int = 3) -> dict:
    """Modèle factoriel statistique (ACP sur rendements standardisés).
    `effective_n` = nombre effectif de paris indépendants (rapport de participation des valeurs propres)."""
    z = ((rets - rets.mean()) / rets.std()).dropna()
    full = PCA().fit(z)
    ev = full.explained_variance_
    k = min(n_factors, rets.shape[1])
    pca = PCA(k).fit(z)
    return {
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "loadings": pd.DataFrame(pca.components_.T, index=rets.columns, columns=[f"F{i + 1}" for i in range(k)]),
        "effective_n": float(ev.sum() ** 2 / (ev**2).sum()),
    }


def market_betas(rets: pd.DataFrame) -> pd.DataFrame:
    """Sensibilité de chaque actif à un facteur « marché » (moyenne des autres actifs) et R²."""
    rows = []
    for c in rets.columns:
        m = rets.drop(columns=c).mean(axis=1)
        df = pd.concat([rets[c], m], axis=1).dropna()
        beta = float(np.cov(df.iloc[:, 0], df.iloc[:, 1])[0, 1] / df.iloc[:, 1].var())
        rows.append({"actif": c, "beta": beta, "r2": float(df.corr().iloc[0, 1] ** 2)})
    return pd.DataFrame(rows).set_index("actif")


# ---------------------------------------------------------------------------
# Poids de portefeuille (décidés avec les seules données passées)
# ---------------------------------------------------------------------------
def equal_weights(win: pd.DataFrame) -> np.ndarray:
    return np.full(win.shape[1], 1.0 / win.shape[1])


def inverse_vol_weights(win: pd.DataFrame) -> np.ndarray:
    w = 1.0 / win.std().to_numpy()
    return w / w.sum()


def min_variance_weights(win: pd.DataFrame) -> np.ndarray:
    """Variance minimale long-seulement, covariance régularisée (Ledoit-Wolf)."""
    cov = LedoitWolf().fit(win.to_numpy()).covariance_
    cov = cov / np.mean(np.diag(cov))  # mise à l'échelle : sinon l'objectif (~1e-5) est sous la tolérance de SLSQP
    n = cov.shape[0]
    res = minimize(lambda w: w @ cov @ w, np.full(n, 1.0 / n), jac=lambda w: 2 * cov @ w, bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}], method="SLSQP")
    return res.x if res.success else np.full(n, 1.0 / n)


WEIGHTERS = {"equal": equal_weights, "inv_vol": inverse_vol_weights, "min_var": min_variance_weights}


def rolling_weights(rets: pd.DataFrame, method: str, lookback: int = 250, every: int = 21) -> pd.DataFrame:
    """Poids décidés à la clôture t avec les rendements jusqu'à t inclus, rééquilibrés toutes les `every` barres.
    Avant la première décision, les poids sont nuls (pas de position)."""
    fn = WEIGHTERS[method]
    w = pd.DataFrame(np.nan, index=rets.index, columns=rets.columns)
    for t in range(lookback, len(rets), every):
        w.iloc[t] = fn(rets.iloc[t - lookback + 1 : t + 1])
    return w.ffill().fillna(0.0)


def run_portfolio(datasets: dict[str, Dataset], signal_fn, method: str, exe: ExecutionModel | None = None,
                  lookback: int = 250, every: int = 21) -> dict:
    """Portefeuille : position de l'actif i = poids_i(t) × signal_i(t), puis coûts propres à chaque marché.

    `signal_fn(ctx)` retourne la position cible dans [-1, 1] (ex. passif = 1, tendance = signe du rendement passé).
    Aucun levier : la somme des poids vaut au plus 1 et |signal| <= 1.
    """
    exe = exe or ExecutionModel()
    grid = common_grid(datasets)
    rets = grid_returns(datasets, grid)
    weights = rolling_weights(rets.iloc[1:], method, lookback, every).reindex(grid).fillna(0.0)
    per_asset = {}
    for sym, ds in datasets.items():
        ctx = Context(ds.bars, build_features(ds.bars, ds.market), ds.market, exe)
        w = weights[sym].reindex(ds.bars.index, method="ffill").fillna(0.0)
        res = run_backtest(ds.bars, signal_fn(ctx) * w, ds.market, exe)
        per_asset[sym] = compound_to_grid(res.net, grid)
    net = pd.DataFrame(per_asset).sum(axis=1)
    return {"net": net, "per_asset": pd.DataFrame(per_asset), "weights": weights}
