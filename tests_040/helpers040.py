"""Outils communs aux tests : marchés synthétiques, séance d'entraînement rapide, jetons de comparaison."""
from __future__ import annotations

import os
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MMLAB_LEDGER_PACE", "0")  # le rythme d'écriture du journal n'a d'intérêt que pour l'affichage en direct

import numpy as np  # noqa: E402

from mmlab.cycle_v3 import open_workspace, run_cycle_v3  # noqa: E402
from mmlab.labeling import PredictionContract  # noqa: E402
from mmlab.protocol import ProtocolPolicy  # noqa: E402
from mmlab.real_data import ingest, rebuild_dataset  # noqa: E402
from mmlab.synthetic import make_universe  # noqa: E402


def make_store(root, n_assets: int = 12, signal: float = 0.0, seed: int = 5, market: str = "crypto", min_bars: int = 600, max_bars: int = 1100):
    """Écrit des marchés synthétiques au format klines Binance et les importe (même procédure que l'interface). Retourne (dépôt, symboles)."""
    root = pathlib.Path(root)
    files = make_universe(root / "dl", n_assets, signal=signal, seed=seed, min_bars=min_bars, max_bars=max_bars)
    store = root / "store"
    for sym, f in files:
        ingest(f, sym, market, "binance_klines", "test synthétique", "aucune", store, synthetic=True)
    return store, [s for s, _ in files]


def run_session(store, ws, focus: str, market: str = "crypto", policy: ProtocolPolicy | None = None, horizon: int = 1):
    """Une séance complète ; retourne (sortie, registre, journal) OUVERTS : l'appelant les ferme."""
    reg, led = open_workspace(ws, pace=0.0)
    ds = rebuild_dataset(pathlib.Path(store) / "manifests" / f"{focus}.json", store)
    out = run_cycle_v3(reg, ds, PredictionContract(ds.market.name, focus, horizon=horizon), policy or ProtocolPolicy.fast(final_test_bars=300), led)
    return out, reg, led


def tmpdir(prefix: str = "mmlab040_") -> pathlib.Path:
    return pathlib.Path(tempfile.mkdtemp(prefix=prefix))


def random_walk_bars(n: int = 400, seed: int = 0):
    """Bougies quotidiennes aléatoires (aucune structure) pour tester le calcul des variables."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.03, n)
    close = 100 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.01, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.01, n)))
    vol = np.exp(rng.normal(8, 0.4, n))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC"))
