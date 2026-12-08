"""Stratégies : références simples (Phase 4) et modèles d'apprentissage automatique (Phase 6).

Chaque stratégie retourne une position CIBLE par barre, décidée à la clôture de cette barre.
Les modèles sont évalués en validation glissante (walk-forward) : à chaque ré-entraînement, seules
les observations dont l'étiquette est déjà connue (purge) sont utilisées, et le normaliseur est
appris dans la fenêtre d'entraînement uniquement.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .backtest import ExecutionModel, forward_return
from .markets import MarketSpec


@dataclass
class Context:
    bars: pd.DataFrame
    feats: pd.DataFrame
    market: MarketSpec
    exe: ExecutionModel


class Strategy:
    name = "strategie"
    active = True  # True : le ciblage de volatilité est appliqué ; False : référence passive

    def freeze(self, ctx: Context, cutoff_pos: int) -> None:
        """Fige les paramètres appris jusqu'à `cutoff_pos` (suivi prospectif). Sans effet par défaut."""

    def target(self, ctx: Context) -> pd.Series:
        raise NotImplementedError


class BuyHold(Strategy):
    name, active = "passif", False

    def target(self, ctx):
        return pd.Series(1.0, index=ctx.bars.index)


class Cash(Strategy):
    name, active = "cash", False

    def target(self, ctx):
        return pd.Series(0.0, index=ctx.bars.index)


class Momentum(Strategy):
    """Suivi de tendance : position dans le sens du rendement passé sur `lookback` barres."""

    def __init__(self, lookback: int = 60):
        self.lookback, self.name = lookback, f"momentum_{lookback}"

    def target(self, ctx):
        return np.sign(np.log(ctx.bars["close"]).diff(self.lookback)).fillna(0.0)


class MeanReversion(Strategy):
    """Retour à la moyenne : vente au-dessus de +entry écarts-types, achat sous -entry."""

    def __init__(self, lookback: int = 20, entry: float = 1.5):
        self.lookback, self.entry, self.name = lookback, entry, f"meanrev_{lookback}"

    def target(self, ctx):
        c = ctx.bars["close"]
        z = (c - c.rolling(self.lookback).mean()) / c.rolling(self.lookback).std()
        return pd.Series(np.where(z > self.entry, -1.0, np.where(z < -self.entry, 1.0, 0.0)), index=c.index)


def walk_forward_predict(
    X: pd.DataFrame,
    y: pd.Series,
    make_model,
    *,
    train_min: int,
    refit_every: int,
    purge: int,
    window: int | None = None,
    min_rows: int = 200,
    winsor: tuple = (1, 99),
) -> tuple[pd.Series, list]:
    """Prévisions hors échantillon par ré-entraînements successifs.

    À la barre de décision s, on n'entraîne que sur les lignes t <= s - purge : c'est la dernière
    ligne dont l'étiquette (rendement jusqu'à t + délai + horizon) est connue en s. Les étiquettes
    d'entraînement sont tronquées aux percentiles `winsor` DE LA FENÊTRE D'ENTRAÎNEMENT.
    """
    n = len(X)
    pred = np.full(n, np.nan)
    Xv, yv = X.to_numpy(float), y.to_numpy(float)
    x_ok = ~np.isnan(Xv).any(axis=1)
    y_ok = x_ok & ~np.isnan(yv)
    log = []
    for s in range(train_min, n, refit_every):
        last = s - purge
        first = 0 if window is None else max(0, last - window + 1)
        rows = np.arange(first, last + 1)
        rows = rows[y_ok[rows]]
        if len(rows) < min_rows:
            continue
        lo, hi = np.percentile(yv[rows], winsor)
        model = make_model().fit(Xv[rows], np.clip(yv[rows], lo, hi))
        block = np.arange(s, min(s + refit_every, n))
        block = block[x_ok[block]]
        if len(block):
            pred[block] = model.predict(Xv[block])
        log.append({"decision_start": s, "last_train_row": int(rows.max()), "n_train": int(len(rows))})
    return pd.Series(pred, index=X.index), log


class MLStrategy(Strategy):
    """Prévoit le rendement (en unités de volatilité) de la barre exécutable suivante.

    Règle de décision tenant compte des coûts : position longue si le rendement espéré dépasse le coût
    d'un côté du marché, courte s'il est inférieur à son opposé, sinon aucune position.
    """

    def __init__(self, kind: str = "ridge", horizon: int = 1, train_min: int = 750, refit_every: int = 126,
                 window: int | None = None, thr_mult: float = 1.0, seed: int = 0):
        if kind not in ("ridge", "gbm"):
            raise ValueError("kind doit valoir 'ridge' ou 'gbm'")
        self.kind, self.horizon, self.train_min, self.refit_every = kind, horizon, train_min, refit_every
        self.window, self.thr_mult, self.seed, self.name = window, thr_mult, seed, kind
        self.model_ = None  # modèle figé (suivi prospectif)
        self.fit_log_: list = []
        self.pred_z_: pd.Series | None = None

    def _make(self):
        if self.kind == "ridge":
            return make_pipeline(StandardScaler(), Ridge(alpha=300.0))
        return HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.05, max_iter=60, min_samples_leaf=60,
            l2_regularization=2.0, random_state=self.seed,
        )

    @staticmethod
    def _columns(feats: pd.DataFrame) -> list[str]:
        return [c for c in feats.columns if c != "vol_ewma"]

    def _label(self, ctx: Context) -> pd.Series:
        return forward_return(ctx.bars, ctx.exe, self.horizon) / ctx.feats["vol_ewma"]

    def freeze(self, ctx, cutoff_pos):
        X, y = ctx.feats[self._columns(ctx.feats)], self._label(ctx)
        rows = np.arange(0, cutoff_pos - (ctx.exe.delay_bars + self.horizon) + 1)
        ok = X.iloc[rows].notna().all(axis=1).to_numpy() & y.iloc[rows].notna().to_numpy()
        rows = rows[ok]
        ytr = y.iloc[rows].to_numpy()
        lo, hi = np.percentile(ytr, [1, 99])
        self.model_ = self._make().fit(X.iloc[rows].to_numpy(), np.clip(ytr, lo, hi))

    def target(self, ctx):
        X = ctx.feats[self._columns(ctx.feats)]
        if self.model_ is not None:
            ok = X.notna().all(axis=1).to_numpy()
            z = np.full(len(X), np.nan)
            if ok.any():
                z[ok] = self.model_.predict(X.to_numpy()[ok])
            pred_z = pd.Series(z, index=X.index)
        else:
            pred_z, self.fit_log_ = walk_forward_predict(
                X, self._label(ctx), self._make, train_min=self.train_min, refit_every=self.refit_every,
                purge=ctx.exe.delay_bars + self.horizon, window=self.window,
            )
        self.pred_z_ = pred_z
        expected = pred_z * ctx.feats["vol_ewma"]
        thr = self.thr_mult * ctx.market.trade_cost_rate(ctx.bars)
        return pd.Series(np.where(expected > thr, 1.0, np.where(expected < -thr, -1.0, 0.0)), index=X.index)


def make_strategy(name: str, train_min: int = 750, refit_every: int = 126, seed: int = 0) -> Strategy:
    if name == "momentum":
        return Momentum(60)
    if name == "meanrev":
        return MeanReversion(20, 1.5)
    if name in ("ridge", "gbm"):
        return MLStrategy(name, train_min=train_min, refit_every=refit_every, seed=seed)
    raise ValueError(f"Stratégie inconnue : {name}")
