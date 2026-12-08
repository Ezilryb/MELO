"""Tests système : registre, suivi prospectif, portefeuille, service, étude complète."""
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from mmlab.backtest import ExecutionModel, apply_vol_target
from mmlab.data import CONTROL_SYMBOLS, SYNTH_SYMBOLS, SyntheticConnector, SyntheticUniverse, load_dataset
from mmlab.demo import run_demo
from mmlab.features import build_features
from mmlab.markets import get_market
from mmlab.models import Context, Momentum
from mmlab.paper import replay_paper
from mmlab.portfolio import WEIGHTERS, common_grid, compound_to_grid, grid_returns, rolling_weights
from mmlab.registry import ExperimentRegistry, PaperLedger
from mmlab.service import Entitlements, ResearchService


def _open_sqlite_files() -> set:
    """Fichiers SQLite actuellement ouverts par ce processus (Linux : /proc ; ailleurs : ensemble vide).
    Sous Windows, un fichier resté ouvert ne peut pas être supprimé : toute connexion doit être fermée."""
    fd_dir = "/proc/self/fd"
    if not os.path.isdir(fd_dir):
        return set()
    found = set()
    for fd in os.listdir(fd_dir):
        try:
            target = os.readlink(os.path.join(fd_dir, fd))
        except OSError:
            continue
        if ".sqlite" in target:
            found.add(target)
    return found


def test_registry_preregistration_and_trial_counting():
    reg, cfg = ExperimentRegistry(), {"a": 1, "lookback": 60}
    i = reg.register("etude", "equity", "SPY", "momentum", cfg)
    try:
        reg.complete(i, {"a": 1, "lookback": 61}, "h", {})
        raise AssertionError("une configuration modifiée après coup doit être refusée")
    except ValueError:
        pass
    reg.complete(i, cfg, "h", {"sharpe": 0.5})
    j = reg.register("etude", "equity", "SPY", "ridge", cfg)
    reg.fail(j, "erreur")
    assert reg.count_trials("etude") == 2  # un essai échoué compte quand même
    reg.log_holdout_look("equity", "SPY", "h", i)
    reg.log_holdout_look("equity", "SPY", "h", j)
    assert reg.holdout_looks("equity", "SPY", "h") == 2
    assert reg.get(i)["status"] == "completed" and reg.get(i)["metrics_json"]["sharpe"] == 0.5


def test_ledger_detects_tampering_and_deletion():
    before = _open_sqlite_files()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        path = Path(d) / "ledger.sqlite"
        with PaperLedger(path) as ledger:
            hashes = [ledger.record_signal("s", "X", pd.Timestamp(f"2025-01-0{k}", tz="UTC"), 1.0) for k in range(1, 6)]
            ledger.record_outcome("s", hashes[0], "X", pd.Timestamp("2025-01-01", tz="UTC"), 0.01)
            assert ledger.verify() == (True, None)
        with closing(sqlite3.connect(path)) as con:
            con.execute("UPDATE ledger SET payload = replace(payload, '\"position\":1.0', '\"position\":-1.0') WHERE seq = 2")
            con.commit()
        assert PaperLedger.verify_file(path) == (False, 2)
        with closing(sqlite3.connect(path)) as con:
            con.execute("DELETE FROM ledger WHERE seq = 2")  # suppression : la chaîne est aussi rompue
            con.commit()
        assert PaperLedger.verify_file(path)[0] is False
        assert _open_sqlite_files() == before  # aucune connexion laissée ouverte (sinon Windows ne peut pas supprimer le fichier)


def test_paper_replay_matches_offline_signals():
    u = SyntheticUniverse(seed=5, start="2019-01-01", end="2021-12-31")
    ds = load_dataset(SyntheticConnector(u), get_market("fx"), "FX_PAIR")
    feats = build_features(ds.bars, ds.market)
    offline = apply_vol_target(Momentum(60).target(Context(ds.bars, feats, ds.market, ExecutionModel())),
                               feats["vol_ewma"], ds.market.periods_per_year, 0.10)
    ledger = PaperLedger()
    out = replay_paper(ds, Momentum(60), ledger, "mom", cutoff_pos=len(ds.bars) - 40, n_steps=30)
    assert np.allclose(out["positions"].to_numpy(), offline.loc[out["positions"].index].to_numpy(), atol=1e-12)
    assert ledger.verify()[0] and len(ledger.frame("signal")) == 30 and len(ledger.frame("outcome")) == 30


def test_portfolio_weights_and_grid_compounding():
    u = SyntheticUniverse(seed=2, start="2018-01-01", end="2021-12-31")
    c = SyntheticConnector(u)
    base = {s: load_dataset(c, get_market(SYNTH_SYMBOLS[s].market), s) for s in ("EQ_ETF", "FX_PAIR", "CRYPTO_BTC")}
    grid = common_grid(base)
    rets = grid_returns(base, grid).iloc[1:]
    for method in WEIGHTERS:
        w = rolling_weights(rets, method, lookback=120, every=21)
        total = w.sum(axis=1)
        assert (w >= -1e-9).all().all() and np.allclose(total[total > 0], 1.0)  # long seulement, sans levier
    daily = base["CRYPTO_BTC"].bars["close"].pct_change().dropna()  # marché 7j/7 composé sur la grille
    assert np.isclose((1 + compound_to_grid(daily, grid)).prod(), (1 + daily).prod(), rtol=1e-9)


def test_service_enforces_entitlements_and_returns_json():
    u = SyntheticUniverse(seed=4, start="2016-01-04", end="2025-12-31")
    svc = ResearchService(SyntheticConnector(u), entitlements=Entitlements(max_datasets=1, max_candidates=2, allowed_models=("momentum", "ridge")))
    req = {"study": "t", "datasets": [{"market": "equity", "symbol": "EQ_ETF"}], "candidates": ["momentum"],
           "overrides": {"train_min": 500, "n_boot": 200}}
    out = svc.run_study(req)
    json.dumps(out)  # entièrement sérialisable
    assert out["n_trials"] == 1 and out["results"][0]["verdict"] in ("AVANTAGE DÉMONTRÉ", "NON DÉMONTRÉ")
    assert svc.get_experiment(out["results"][0]["exp_id"])["status"] == "completed"
    for bad in ({**req, "candidates": ["gbm"]}, {**req, "datasets": req["datasets"] * 2}):
        try:
            svc.run_study(bad)
            raise AssertionError("dépassement de droits non refusé")
        except PermissionError:
            pass


def test_end_to_end_reference_draw():
    """Tirage de référence (graine 7) : garde-fou de non-régression. La puissance réelle se mesure par Monte-Carlo."""
    before = _open_sqlite_files()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        R = run_demo(d, verbose=False)
        assert _open_sqlite_files() == before  # les registres sont refermés à la fin de la démonstration
        h, t = R["headline"], R["table"]
        assert h["neg_total"] == 16 and h["neg_false_positive"] == 0  # aucune « découverte » là où il n'y a rien
        ctrl = t[t["symbole"].isin(CONTROL_SYMBOLS)].set_index("modèle")
        assert ctrl.loc["momentum", "verdict"] == "AVANTAGE DÉMONTRÉ"  # l'effet injecté est détecté
        assert ctrl.loc["meanrev", "verdict"] == "NON DÉMONTRÉ"
        assert R["n_trials"] == 20 and R["paper"]["ledger_ok"] and R["paper"]["tamper"]["detected"]
        assert sum(len(v) for v in R["audits"].values()) == 0
        assert (Path(d) / "rapport_demo.html").stat().st_size > 50_000 and (Path(d) / "resultats.json").exists()
