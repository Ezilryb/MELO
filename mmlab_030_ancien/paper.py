"""Simulation prospective (« paper trading ») : aucune exécution d'ordre réel.

Étapes : (1) on FIGE la stratégie avec les seules données jusqu'au point de gel ; (2) on rejoue les barres
suivantes UNE PAR UNE, en ne montrant à la stratégie que les données disponibles à cet instant, et chaque
signal est inscrit dans le registre chaîné ; (3) une fois les prix suivants connus, les résultats réalisés
sont inscrits à leur tour, sans jamais modifier les signaux.
"""
from __future__ import annotations

import pandas as pd

from .backtest import ExecutionModel, apply_vol_target, run_backtest
from .data import Dataset
from .features import build_features
from .models import Context, Strategy
from .registry import PaperLedger


def replay_paper(
    ds: Dataset,
    strategy: Strategy,
    ledger: PaperLedger,
    strategy_id: str,
    cutoff_pos: int,
    n_steps: int = 40,
    exec_price: str = "open",
    delay_bars: int = 1,
    vol_target: float | None = 0.10,
    max_leverage: float = 1.0,
) -> dict:
    bars, mk = ds.bars, ds.market
    exe = ExecutionModel(exec_price, delay_bars)

    head = bars.iloc[: cutoff_pos + 1]  # gel : rien de postérieur au point de gel n'est utilisé
    strategy.freeze(Context(head, build_features(head, mk), mk, exe), cutoff_pos)

    positions, hashes = {}, {}
    for k in range(cutoff_pos + 1, min(cutoff_pos + 1 + n_steps, len(bars))):
        sub = bars.iloc[: k + 1]  # données disponibles à la clôture de la barre k
        feats = build_features(sub, mk)
        tgt = strategy.target(Context(sub, feats, mk, exe))
        if strategy.active and vol_target:
            tgt = apply_vol_target(tgt, feats["vol_ewma"], mk.periods_per_year, vol_target, max_leverage)
        ts, pos = sub.index[-1], float(tgt.iloc[-1])
        positions[ts] = pos
        hashes[ts] = ledger.record_signal(strategy_id, ds.symbol, ts, pos, {"gel": str(bars.index[cutoff_pos].date())})

    full = pd.Series(positions).reindex(bars.index).fillna(0.0)
    res = run_backtest(bars, full, mk, exe, 1.0, max_leverage)
    realized = {}
    for ts, h in hashes.items():
        k = bars.index.get_loc(ts) + exe.delay_bars  # barre pendant laquelle la position du signal est détenue
        if k < len(bars) and bars.index[k] in res.net.index:
            realized[ts] = float(res.net.loc[bars.index[k]])
            ledger.record_outcome(strategy_id, h, ds.symbol, ts, realized[ts])
    return {"positions": pd.Series(positions), "realized": pd.Series(realized), "n_signals": len(positions)}
