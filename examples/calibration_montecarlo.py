"""Calibration du protocole par simulation de Monte-Carlo : taux de faux positifs et puissance.

Pour chaque graine, un NOUVEL univers est simulé (4 marchés sans avantage + 1 contrôle positif), l'étude
complète est exécutée et les verdicts sont comptés. On compare le protocole à des critères « naïfs »
qu'un backtest isolé pourrait utiliser. Durée : ~9 s par univers.
Usage : python examples/calibration_montecarlo.py [n_univers] [dossier_sortie] [budget_secondes]
Le calcul est REPRENABLE : chaque univers terminé est sauvegardé ; relancer la commande poursuit où elle s'est arrêtée.
"""
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from mmlab.data import CONTROL_SYMBOLS, SYNTH_SYMBOLS, SyntheticConnector, SyntheticUniverse, load_dataset  # noqa: E402
from mmlab.markets import get_market  # noqa: E402
from mmlab.pipeline import StudyConfig, evaluate_dataset, finalize_study  # noqa: E402
from mmlab.registry import ExperimentRegistry  # noqa: E402


def one_universe(seed: int) -> pd.DataFrame:
    cfg = StudyConfig(name=f"mc-{seed}", seed=seed, n_boot=500)
    connector, registry = SyntheticConnector(SyntheticUniverse(seed)), ExperimentRegistry()
    results = [evaluate_dataset(load_dataset(connector, get_market(sp.market), s), cfg, registry) for s, sp in SYNTH_SYMBOLS.items()]
    table = finalize_study(results, cfg, registry)
    registry.close()
    table["univers"] = seed
    return table


def main(n: int = 20, out: str = "sortie_calibration", budget_s: float = 1e9) -> dict | None:
    warnings.simplefilter("ignore")
    parts = Path(out) / "parties"
    parts.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for seed in range(1, n + 1):
        f = parts / f"univers_{seed:03d}.csv"
        if f.exists():
            continue
        if time.time() - t0 > budget_s:
            print(f"Budget de temps atteint : {len(list(parts.glob('univers_*.csv')))}/{n} univers terminés. Relancer pour poursuivre.")
            return None
        one_universe(seed).to_csv(f, index=False)
        print(f"[{time.time() - t0:5.0f}s] univers {seed}/{n}", flush=True)
    allr = pd.concat([pd.read_csv(f) for f in sorted(parts.glob("univers_*.csv"))], ignore_index=True)
    neg, pos = allr[~allr["symbole"].isin(CONTROL_SYMBOLS)], allr[allr["symbole"].isin(CONTROL_SYMBOLS)]
    demo = "AVANTAGE DÉMONTRÉ"
    summary = {
        "n_univers": n,
        "essais_sans_avantage": int(len(neg)),
        "faux_positifs_protocole": int((neg["verdict"] == demo).sum()),
        "naif_sharpe_net_positif": int((neg["sharpe_net"] > 0).sum()),
        "naif_sharpe_net_sup_0_5": int((neg["sharpe_net"] > 0.5).sum()),
        "naif_ic95_au_dessus_de_zero": int((neg["ic_bas"] > 0).sum()),
        "naif_ic95_au_dessus_de_zero_et_p_ajustee_inf_5pct": int(((neg["ic_bas"] > 0) & (neg["p_ajustee"] < 0.05)).sum()),
        "max_sharpe_net_observe_sans_avantage": float(neg["sharpe_net"].max()),
        "puissance_controle_positif": {
            m: {"detecte": int((g["verdict"] == demo).sum()), "sur": int(len(g))} for m, g in pos.groupby("modèle")
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    (Path(out) / "calibration_montecarlo.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    allr.drop(columns=["criteres_echoues"]).to_csv(Path(out) / "calibration_montecarlo_detail.csv", index=False)
    return summary


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20,
         sys.argv[2] if len(sys.argv) > 2 else "sortie_calibration",
         float(sys.argv[3]) if len(sys.argv) > 3 else 1e9)
