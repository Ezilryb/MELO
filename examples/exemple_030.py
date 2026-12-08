"""Exemple complet 0.3.0 sur données SYNTHÉTIQUES (aucune donnée de marché réelle).

Deux mondes de dix ans de barres quotidiennes (marché de type cryptomonnaie) :
  * « signal »    : une tendance lente est injectée → le protocole peut la détecter (avec un test final de 1 000 barres) ;
  * « sans signal » : aucun avantage → la bonne réponse est « preuves insuffisantes ».
Le flux suit EXACTEMENT celui des données réelles : importation → vérification → audit → étude → cycle → prédictions → suivi.

    python examples/exemple_030.py --out exemple_sortie_030 [--mc-dir /chemin/sortie_mc]
"""
import argparse
import pathlib
import shutil
import sys
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.simplefilter("ignore")

from mmlab.__main__ import main  # noqa: E402
from mmlab.cycle_v3 import open_workspace, run_cycle_v3  # noqa: E402
from mmlab.data import SyntheticConnector, SyntheticUniverse, SynthSpec, load_dataset  # noqa: E402
from mmlab.labeling import PredictionContract  # noqa: E402
from mmlab.markets import get_market  # noqa: E402
from mmlab.model_registry import ModelRegistry  # noqa: E402
from mmlab.monitor import health_board, reconcile  # noqa: E402
from mmlab.predict import PredictionEngine  # noqa: E402
from mmlab.protocol import ProtocolPolicy  # noqa: E402
from mmlab.registry import PaperLedger  # noqa: E402
from mmlab.reports import export_predictions, monitoring_report  # noqa: E402


def synthetic_raw(seed: int, strength: float):
    uni = SyntheticUniverse(seed=seed, start="2008-01-02", end="2021-12-31")
    spec = SynthSpec("crypto", 0.30, 0.55, 1.00, 0.15, 3.5, trend_strength=strength, trend_halflife=20, gap_share=0.02, start_price=100.0)
    return uni, spec, SyntheticConnector(uni, {"X": spec}).fetch("X")


def write_klines(path: pathlib.Path, raw) -> None:
    """Fichier au format « bougies Binance » (sans en-tête, millisecondes) : le format d'un fournisseur, rempli de données synthétiques."""
    ms = raw.index.as_unit("ms").astype("int64").to_numpy()
    rows = [f"{t},{o},{h},{l},{c},{v},{t + 86399999},0,1,0,0,0" for t, o, h, l, c, v in zip(ms, raw["open"], raw["high"], raw["low"], raw["close"], raw["volume"])]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def run(out: pathlib.Path, mc_dir: pathlib.Path | None) -> None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    store, tmp = out / "donnees", out / "_fixtures"
    tmp.mkdir()
    worlds = {"FIXTURE_SIGNAL": (40, 0.5), "FIXTURE_SANS_SIGNAL": (21, 0.0)}
    for sym, (seed, strength) in worlds.items():
        _, _, raw = synthetic_raw(seed, strength)
        write_klines(tmp / f"FIXTURE_SYNTHETIC_{sym}.csv", raw)
        main(["data-import", "--file", str(tmp / f"FIXTURE_SYNTHETIC_{sym}.csv"), "--symbol", sym, "--market", "crypto", "--format", "binance_klines", "--source",
              "fichier SYNTHÉTIQUE fabriqué par examples/exemple_030.py", "--license", "aucune restriction : données synthétiques", "--store", str(store), "--synthetic"])
    main(["data-audit", "--store", str(store), "--out", str(out / "audit")])
    for sym in worlds:
        main(["study", "--store", str(store), "--symbol", sym, "--final-bars", "1000", "--out", str(out / f"etude_{sym.lower()}")])
    # cycle de vie : le protocole décide, le registre exécute, la production prédit, le suivi réconcilie
    uni, spec, _ = synthetic_raw(40, 0.5)
    ds = load_dataset(SyntheticConnector(uni, {"X": spec}), get_market("crypto"), "X")
    work = out / "espace_de_travail"
    reg, pled = open_workspace(work)
    cyc = run_cycle_v3(reg, ds, PredictionContract("crypto", "X", horizon=1), ProtocolPolicy.fast(final_test_bars=1000), pled)
    print(f"cycle : {cyc['status']} → {cyc['decision']} ({cyc['version_id']})")
    key = cyc["key"]
    reg.close()
    n = len(ds.bars)
    with ModelRegistry(work / "registry", readonly=True) as ro, PaperLedger(work / "paper.sqlite") as led:
        eng = PredictionEngine(ro, led)
        for pos in range(n - 8, n - 1, 2):  # les dernières prédictions ont une issue EN ATTENTE
            eng.predict(ds, key, asof=ds.bars.index[pos])
        reconcile(led, ds, key)
        export_predictions(led, key, out / "suivi" / "predictions.csv")
        hp, _ = monitoring_report(health_board(ro, led, ds, key), out / "suivi")
        print(f"suivi : {hp}")
    shutil.rmtree(tmp)
    if mc_dir and (mc_dir / "summary.json").exists():
        mcout = out / "simulation_monte_carlo"
        mcout.mkdir()
        shutil.copy(mc_dir / "summary.json", mcout / "summary.json")
        main(["mc-report", "--dir", str(mcout)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exemple_sortie_030")
    ap.add_argument("--mc-dir", default=None)
    a = ap.parse_args()
    run(pathlib.Path(a.out), pathlib.Path(a.mc_dir) if a.mc_dir else None)
