"""Calibration Monte-Carlo de la PORTE DE VALIDATION du cycle de vie : fausses promotions et puissance.

Pour chaque tirage (marché et bruit différents), on construit le jeu de données jusqu'à fin 2019, puis on exécute UN
cycle d'entraînement / validation / décision (premier cycle : aucun champion). On compte combien de fois un modèle est
promu, selon que l'effet injecté est nul (fausse promotion) ou fort (puissance).

Usage :
    python examples/calibration_cycle.py --draws 40 --strength 0.0
    python examples/calibration_cycle.py --draws 24 --strength 0.5 --val-years 3 --halflife 20

Avec --cycles k (> 1), chaque tirage enchaîne k cycles espacés de 183 barres (comme le réentraînement semestriel) et on
mesure aussi la probabilité d'AU MOINS UNE promotion sur les k cycles : en exploitation, la probabilité d'une fausse
promotion se cumule d'un cycle à l'autre (tests séquentiels).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.simplefilter("ignore")


def one_run(job: tuple) -> dict:
    i, strength, val_years, halflife, cycles = job
    from mmlab.data import SYNTH_SYMBOLS, SyntheticConnector, SyntheticUniverse, load_dataset
    from mmlab.evaluate import ValidationPolicy
    from mmlab.markets import get_market
    from mmlab.model_registry import ModelRegistry
    from mmlab.retrain import RetrainPolicy, run_cycle

    import pandas as pd

    end = pd.Timestamp("2019-12-31") + pd.Timedelta(days=183 * (cycles - 1))
    universe = SyntheticUniverse(1000 + i, "2012-01-02", str(end.date()))
    conn = SyntheticConnector(universe, {"MC": replace(SYNTH_SYMBOLS["CRYPTO_TREND_CTRL"], trend_strength=strength, trend_halflife=halflife)})
    decisions, valid = [], []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, ModelRegistry(tmp) as reg:
        for k in range(cycles):
            ds = load_dataset(conn, get_market("crypto"), "MC", end=pd.Timestamp("2019-12-31") + pd.Timedelta(days=183 * k))
            out = run_cycle(reg, ds, RetrainPolicy(val_years=val_years, validation=ValidationPolicy(n_boot=500)), force=True)
            decisions.append(out["decision"])
            valid.append(sum(c["verdict"] == "VALIDÉ" for c in out.get("candidates", {}).values()))
            if k == 0:
                cands = out.get("candidates", {})
                first_failed = sorted({f for c in cands.values() for f in c["failed"]})
    return {"i": i, "decision": decisions[0], "decisions": decisions, "failed": first_failed, "n_valid": valid[0], "n_valid_all": valid}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=24)
    ap.add_argument("--strength", type=float, default=0.0, help="intensité de la tendance injectée (0 = aucun effet)")
    ap.add_argument("--val-years", type=float, default=2.0)
    ap.add_argument("--halflife", type=int, default=60, help="demi-vie de la tendance injectée, en barres")
    ap.add_argument("--cycles", type=int, default=1, help="nombre de cycles consécutifs par tirage (espacés de 183 barres)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    t = time.time()
    jobs = [(i, a.strength, a.val_years, a.halflife, a.cycles) for i in range(a.draws)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(one_run, jobs))
    promoted = sum(r["decision"] == "promoted" for r in res)
    fails = Counter(f for r in res if r["decision"] != "promoted" for f in r["failed"])
    summary = {"draws": a.draws, "strength": a.strength, "halflife": a.halflife, "val_years": a.val_years, "promoted": promoted,
               "promotion_rate": promoted / a.draws, "most_common_failures": fails.most_common(5), "seconds": round(time.time() - t, 1)}
    if a.cycles > 1:
        per_cycle = sum(d == "promoted" for r in res for d in r["decisions"])
        summary.update(cycles=a.cycles, promotions_over_all_cycles=per_cycle, cycles_total=a.draws * a.cycles,
                       draws_with_at_least_one_promotion=sum(any(d == "promoted" for d in r["decisions"]) for r in res))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
