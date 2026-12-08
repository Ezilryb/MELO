"""Fabrique de jeux de données synthétiques pour les tests 0.3.0 (aucune donnée de marché réelle)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from mmlab.data import SyntheticConnector, SyntheticUniverse, SynthSpec, load_dataset
from mmlab.markets import get_market


def make_dataset(seed: int = 7, strength: float = 0.0, market: str = "crypto", start: str = "2012-01-02", end: str = "2021-12-31",
                 tail_df: float = 3.5, halflife: int = 20, trend_end: str | None = None, symbol: str = "X"):
    uni = SyntheticUniverse(seed=seed, start=start, end=end)
    spec = SynthSpec(market, 0.30, 0.55, 1.00, 0.15, tail_df, trend_strength=strength, trend_halflife=halflife, trend_end=trend_end,
                     gap_share=0.02, start_price=100.0)
    return load_dataset(SyntheticConnector(uni, {symbol: spec}), get_market(market), symbol)


def replace_future(ds, from_pos: int, seed: int = 123, mode: str = "reverse"):
    """Copie du jeu de données dont les barres à partir de `from_pos` sont remplacées (rendements inversés ou aléatoires).

    Sert à prouver que le futur ne change rien à ce qui a été appris ou sélectionné avant lui.
    """
    bars = ds.bars.copy()
    close = bars["close"].to_numpy(float)
    lr = np.diff(np.log(close), prepend=np.log(close[0]))
    new = lr.copy()
    if mode == "reverse":
        new[from_pos:] = -lr[from_pos:]
    else:
        rng = np.random.default_rng(seed)
        new[from_pos:] = rng.permutation(lr[from_pos:])
    new_close = np.exp(np.log(close[from_pos - 1]) + np.concatenate([np.zeros(from_pos), np.cumsum(new[from_pos:])]))
    new_close[:from_pos] = close[:from_pos]
    ratio = new_close / close
    for c in ("open", "high", "low", "close"):
        bars[c] = bars[c].to_numpy(float) * np.where(np.arange(len(bars)) >= from_pos, ratio, 1.0)
    return dataclasses.replace(ds, bars=bars)
