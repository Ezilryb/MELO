"""Démonstration de bout en bout : 4 marchés + 1 contrôle positif, protocole complet, rapport HTML.

Contrôles négatifs : un marché par catégorie, SANS aucun avantage exploitable -> le système ne doit
rien « découvrir ». Contrôle positif : une tendance lente est injectée -> le système doit la détecter.
Un système qui échoue au contrôle négatif ne mérite pas d'être utilisé sur de vrais marchés. Le contrôle positif, lui, mesure
la PUISSANCE : un tirage unique n'en donne qu'une idée ; la mesure fiable est dans examples/calibration_montecarlo.py.
"""
from __future__ import annotations

import json
import platform
import shutil
import sqlite3
import tempfile
import time
import warnings
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

import mmlab
from .backtest import ExecutionModel, max_drawdown, sharpe_ratio
from .data import CONTROL_SYMBOLS, SYNTH_SYMBOLS, SyntheticConnector, SyntheticUniverse, load_dataset
from .features import VolRegimeDetector, build_features, causality_audit
from .markets import get_market
from .models import MLStrategy, Momentum
from .paper import replay_paper
from .pipeline import StudyConfig, evaluate_dataset, finalize_study
from .portfolio import (avg_pairwise_corr, common_grid, correlation_by_regime, grid_returns, market_betas, pca_factors,
                        run_portfolio)
from .registry import ExperimentRegistry, PaperLedger, code_fingerprint, to_jsonable
from .reporting import render_report
from .stats import bootstrap_sharpe

GRID_PPY = 260  # jours ouvrés par an (grille commune)


def _portfolio_section(datasets, t_hold, cfg):
    exe = ExecutionModel(cfg.exec_price, cfg.delay_bars)
    passive = lambda ctx: pd.Series(1.0, index=ctx.bars.index)  # noqa: E731
    trend = lambda ctx: Momentum(60).target(ctx)  # noqa: E731
    variants = [
        ("Passif · poids égaux", passive, "equal"),
        ("Passif · inverse de la volatilité", passive, "inv_vol"),
        ("Passif · variance minimale (Ledoit-Wolf)", passive, "min_var"),
        ("Tendance 60 j · inverse de la volatilité", trend, "inv_vol"),
    ]
    rows, curves, weights = [], {}, {}
    for label, fn, method in variants:
        out = run_portfolio(datasets, fn, method, exe)
        hold = out["net"][out["net"].index >= t_hold]
        bs = bootstrap_sharpe(hold.to_numpy(), GRID_PPY, cfg.n_boot, cfg.mean_block, cfg.seed)
        rows.append({
            "portefeuille": label, "sharpe_net": bs["sharpe"], "ic_bas": bs["ci_low"], "ic_haut": bs["ci_high"],
            "rend_ann": float((1 + hold).prod() ** (GRID_PPY / len(hold)) - 1), "vol_ann": float(hold.std(ddof=1) * np.sqrt(GRID_PPY)),
            "max_dd": max_drawdown(hold),
        })
        curves[label] = (1 + hold).cumprod() - 1
        weights[label] = out["weights"][out["weights"].index >= t_hold].mean()
    return pd.DataFrame(rows), curves, pd.DataFrame(weights).T


def _tamper_check(ledger_path: Path) -> dict:
    """Altère une copie du registre : la vérification doit détecter la modification."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        copy = Path(tmp) / "copie.sqlite"
        shutil.copy(ledger_path, copy)
        with closing(sqlite3.connect(str(copy))) as con:
            con.execute("UPDATE ledger SET payload = replace(payload, '\"position\":', '\"position\":9') WHERE seq = 3")
            con.commit()
        ok, bad = PaperLedger.verify_file(copy)
    return {"detected": (not ok), "first_bad_row": bad}


def run_demo(out_dir, fast: bool = False, seed: int = 7, verbose: bool = True) -> dict:
    """Exécute l'étude complète et écrit : rapport HTML, résultats JSON, registres SQLite.

    Les connexions aux registres sont toujours fermées à la fin (sinon Windows verrouille les fichiers)."""
    opened: list = []
    try:
        return _run_demo(out_dir, fast, seed, verbose, opened)
    finally:
        for resource in opened:
            resource.close()


def _run_demo(out_dir, fast: bool, seed: int, verbose: bool, opened: list) -> dict:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reg_path, led_path = out / "registre_experiences.sqlite", out / "registre_signaux.sqlite"
    for p in (reg_path, led_path):
        p.unlink(missing_ok=True)

    def log(msg):
        if verbose:
            print(f"[{time.time() - t0:5.1f}s] {msg}", flush=True)

    cfg = StudyConfig(
        name="demo-multimarche", seed=seed,
        **({"train_min": 500, "refit_every": 126, "n_boot": 300} if fast else {}),
    )
    start = "2017-01-02" if fast else "2012-01-02"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        connector = SyntheticConnector(SyntheticUniverse(seed, start, "2025-12-31"))
        datasets = {}
        for sym, spec in SYNTH_SYMBOLS.items():
            datasets[sym] = load_dataset(connector, get_market(spec.market), sym)
            log(f"données {sym:<18} {len(datasets[sym].bars):>5} barres · qualité : {datasets[sym].quality.summary()}")

        audits = {s: causality_audit(lambda b, m=d.market: build_features(b, m), d.bars, n_cuts=3) for s, d in datasets.items()}
        log(f"audit anti-fuite : {sum(len(v) for v in audits.values())} variable(s) non causale(s)")

        registry = ExperimentRegistry(reg_path)
        opened.append(registry)
        results = []
        for sym, ds in datasets.items():
            results.append(evaluate_dataset(ds, cfg, registry))
            log(f"évalué {sym} ({len(cfg.candidates)} modèles + 3 références)")
        table = finalize_study(results, cfg, registry)

        # relations entre actifs (marchés sans avantage injecté uniquement)
        base = {s: d for s, d in datasets.items() if s not in CONTROL_SYMBOLS}
        grid = common_grid(base)
        rets = grid_returns(base, grid).iloc[1:]
        eq = build_features(base["EQ_ETF"].bars, base["EQ_ETF"].market)["vol_ewma"]
        regime = VolRegimeDetector(2, seed).fit(eq).predict(eq).reindex(grid, method="ffill")
        pca = pca_factors(rets)
        cross = {"corr": rets.corr(), "avg_corr": avg_pairwise_corr(rets), "by_regime": correlation_by_regime(rets, regime),
                 "pca": pca, "betas": market_betas(rets)}
        log("relations entre actifs : corrélations par régime, ACP, bêtas")

        t_hold = results[0].t_hold
        port_table, port_curves, port_weights = _portfolio_section(base, t_hold, cfg)
        log("portefeuilles multi-marchés évalués")

        # suivi prospectif : stratégie figée, rejeu barre par barre, registre chaîné
        ctrl = datasets["CRYPTO_TREND_CTRL"]
        n_steps = 20 if fast else 40
        ledger = PaperLedger(led_path)
        opened.append(ledger)
        paper = replay_paper(ctrl, MLStrategy("ridge", train_min=cfg.train_min), ledger, "ridge@CRYPTO_TREND_CTRL",
                             cutoff_pos=len(ctrl.bars) - n_steps - 5, n_steps=n_steps, vol_target=cfg.vol_target)
        ok, bad = ledger.verify()
        paper.update({"ledger_ok": ok, "tamper": _tamper_check(led_path), "n_rows": int(len(ledger.frame())),
                      "cutoff": str(ctrl.bars.index[len(ctrl.bars) - n_steps - 5].date())})
        log(f"suivi prospectif : {paper['n_signals']} signaux enregistrés · chaîne intacte : {ok} · altération détectée : {paper['tamper']['detected']}")

    neg = table[~table["symbole"].isin(CONTROL_SYMBOLS)]
    pos = table[table["symbole"].isin(CONTROL_SYMBOLS)]
    R = {
        "meta": {
            "version": mmlab.__version__, "code_version": code_fingerprint(), "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "fast": fast, "seed": seed, "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        },
        "config": cfg, "datasets": datasets, "audits": audits, "results": results, "table": table, "cross": cross,
        "portfolio": port_table, "portfolio_curves": port_curves, "portfolio_weights": port_weights, "paper": paper,
        "n_trials": registry.count_trials(cfg.name), "t_hold": t_hold,
        "headline": {
            "neg_total": int(len(neg)), "neg_false_positive": int((neg["verdict"] == "AVANTAGE DÉMONTRÉ").sum()),
            "pos_total": int(len(pos)), "pos_detected": int((pos["verdict"] == "AVANTAGE DÉMONTRÉ").sum()),
        },
    }
    render_report(R, out / "rapport_demo.html")
    payload = {
        "meta": R["meta"], "config": cfg, "headline": R["headline"], "n_trials": R["n_trials"],
        "quality": [d.quality.to_dict() for d in datasets.values()], "audits": audits,
        "table": table.to_dict("records"), "portfolio": port_table.to_dict("records"),
        "cross": {"avg_corr": cross["avg_corr"], "by_regime": cross["by_regime"], "explained_variance_ratio": pca["explained_variance_ratio"],
                  "effective_n": pca["effective_n"]},
        "paper": {k: v for k, v in paper.items() if k not in ("positions", "realized")},
    }
    (out / "resultats.json").write_text(json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"rapport écrit : {out / 'rapport_demo.html'}")
    R["elapsed_s"] = time.time() - t0
    return R
