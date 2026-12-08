"""Démonstration du cycle de vie complet, en TEMPS SIMULÉ, sur données synthétiques.

Chaque actif est rejoué jour après jour comme en production : les données n'arrivent que jusqu'à la date simulée, le
laboratoire met à jour son magasin, rapproche les résultats connus, dresse le bilan de santé du champion, réentraîne
quand c'est l'heure, puis prédit. Trois situations dont on connaît la vérité (car on a fabriqué les données) :

  * CRYPTO_REGIME : un effet de tendance FORT existe jusqu'à une date, puis disparaît (changement de régime). Le système
    doit promouvoir un modèle, constater plus tard qu'il n'est plus confirmé, et ne jamais le remplacer par un modèle qui
    ne passe pas la validation ;
  * CRYPTO_NULL   : aucun effet. Aucun modèle ne doit être promu, donc aucune prédiction ne doit être émise ;
  * EQ_ETF        : aucun effet, sur un autre marché (actions/ETF : jours ouvrés, dividendes, ventes à découvert interdites).

À LIRE AVANT D'INTERPRÉTER : l'effet est volontairement fort pour que la promotion soit observable. Ce n'est pas une
estimation de ce que le système ferait sur de vrais marchés, où les effets sont faibles et la validation, volontairement
conservatrice, ne promouvra le plus souvent aucun modèle (voir la calibration Monte-Carlo dans le README).
Le tirage montré est UN tirage : ses résultats ne se généralisent pas.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .data import SYNTH_SYMBOLS, DataConnector, SyntheticConnector, SyntheticUniverse
from .evaluate import ValidationPolicy
from .lab import QuantLab
from .model_registry import ModelRegistry
from .monitor import MonitorPolicy, prediction_frame, realized_series, strategy_performance
from .registry import PaperLedger, to_jsonable
from .retrain import RetrainPolicy, policy_key


class AsOfConnector(DataConnector):
    """Simule l'arrivée progressive des données : ne livre que ce qui existe à la date simulée (`end`)."""

    def __init__(self, inner: DataConnector):
        self.inner, self.end = inner, None

    def fetch(self, symbol, start=None, end=None):
        return self.inner.fetch(symbol, start, self.end if end is None else end)


@dataclass(frozen=True)
class Scenario:
    symbol: str
    market: str
    title: str
    truth: str
    spec: object = None  # SynthSpec de remplacement (None : symbole standard du simulateur)


def scenarios(shift_date: str) -> list[Scenario]:
    base = SYNTH_SYMBOLS["CRYPTO_TREND_CTRL"]
    return [
        Scenario("CRYPTO_REGIME", "crypto", "Effet fort qui disparaît", f"tendance rapide injectée (demi-vie 20 barres) jusqu'au {shift_date}, aucune après",
                 replace(base, trend_strength=0.5, trend_halflife=20, trend_end=shift_date)),
        Scenario("CRYPTO_NULL", "crypto", "Contrôle négatif (cryptomonnaie)", "aucun effet injecté", replace(base, trend_strength=0.0)),
        Scenario("EQ_ETF", "equity", "Contrôle négatif (actions / ETF)", "aucun effet injecté"),
    ]


CONFIGS = {
    "full": dict(build="2019-12-31", end="2025-12-31", shift="2022-06-30", monitor_every=21, n_boot=1000, cusum_sims=1000),
    "fast": dict(build="2020-12-31", end="2023-06-30", shift="2022-03-31", monitor_every=42, n_boot=300, cusum_sims=300),
}


def _cycle_summary(date, c: dict) -> dict:
    return {"date": date, "decision": c["decision"], "reason": c.get("reason"), "cycle_reason": c.get("cycle_reason"),
            "n_bars": c.get("n_bars"), "window": c.get("window"), "champion_before": c.get("champion_before"),
            "champion_after": c.get("champion_after"), "champion_revalidation": c.get("champion_revalidation"),
            "candidates": {v: {k: x[k] for k in ("kind", "params", "verdict", "failed", "dsr", "sharpe", "auc")} for v, x in c.get("candidates", {}).items()}}


def _health_summary(date, h: dict) -> dict:
    perf, cus, deg, dr = h.get("performance") or {}, h.get("cusum") or {}, h.get("degradation") or {}, h.get("drift") or {}
    return {"date": date, "status": h["status"], "reasons": h.get("reasons", []), "model_version": h.get("model_version"),
            "confirmed": h.get("model_confirmed"), "n_resolved": h.get("n_resolved"), "auc": perf.get("auc"), "bss": perf.get("bss"),
            "cusum_available": cus.get("available", False), "cusum_last": cus.get("last"), "cusum_h": cus.get("h"), "cusum_alarm": cus.get("alarm"),
            "degradation_p": deg.get("p_value"), "drift_level": dr.get("level"), "drift_flagged": dr.get("flagged", [])}


def run_asset(sc: Scenario, universe: SyntheticUniverse, cfg: dict, workdir: Path, verbose: bool = True) -> dict:
    conn = AsOfConnector(SyntheticConnector(universe, {sc.symbol: sc.spec} if sc.spec is not None else None))
    retrain = RetrainPolicy(validation=ValidationPolicy(n_boot=cfg["n_boot"]))
    monitor = MonitorPolicy(cusum_sims=cfg["cusum_sims"])
    day1 = pd.Timedelta(days=1)
    t_start = time.time()
    with QuantLab(workdir / sc.symbol, conn, retrain, monitor) as lab:
        build_ts = pd.Timestamp(cfg["build"], tz="UTC")
        conn.end = build_ts
        lab.update_data(sc.market, sc.symbol, now=build_ts + day1)
        key = lab.key(sc.market, sc.symbol)
        cycles, timeline, statuses = [], [], {}
        first = lab.build(sc.market, sc.symbol)
        cycles.append(_cycle_summary(build_ts.date().isoformat(), first))
        if verbose:
            print(f"  [{sc.symbol}] {build_ts.date()} cycle initial : {first['decision']} — {first.get('reason')}", flush=True)

        days = pd.date_range(build_ts + day1, pd.Timestamp(cfg["end"], tz="UTC"), freq="D")
        for k, day in enumerate(days):
            conn.end = day
            res = lab.daily(sc.market, sc.symbol, now=day + day1, monitor=(k % cfg["monitor_every"] == 0))
            st = res["prediction"]["status"]
            statuses[st] = statuses.get(st, 0) + 1
            if res["health"] is not None:
                timeline.append(_health_summary(day.date().isoformat(), res["health"]))
            if res["cycle"] is not None:
                cycles.append(_cycle_summary(day.date().isoformat(), res["cycle"]))
                if verbose:
                    c = res["cycle"]
                    print(f"  [{sc.symbol}] {day.date()} cycle : {c['decision']} — {c.get('reason')}", flush=True)

        final = lab.monitor(sc.market, sc.symbol)
        timeline.append(_health_summary(pd.Timestamp(cfg["end"]).date().isoformat(), final))
        ds = lab.dataset(sc.market, sc.symbol)
        frame = prediction_frame(lab.ledger, key)
        strategy = strategy_performance(frame, ds, seed=0) if len(frame) else {}
        curves = {}
        if len(frame):
            net, passive = realized_series(frame, ds)
            step = max(1, len(net) // 300)
            curves = {"dates": [d.date().isoformat() for d in net.index[::step]],
                      "strategy": [float(v) for v in ((1 + net).cumprod() - 1).iloc[::step]],
                      "passive": [float(v) for v in ((1 + passive).cumprod() - 1).iloc[::step]]}
        versions = [{k: v[k] for k in ("version_id", "kind", "stage", "train_end", "confirmed")} | {
            "params": v["meta_json"]["params"], "verdict": (v["validation_json"] or {}).get("verdict"),
            "window": (v["validation_json"] or {}).get("window"), "failed": (v["validation_json"] or {}).get("failed")}
            for v in lab.registry.versions(key)]
        events = lab.registry.events(key)
        integrity = {"ledger_chain_ok": lab.ledger.verify()[0], "artifacts_ok": lab.registry.verify() == [],
                     "n_ledger_rows": int(lab.ledger.con.execute("SELECT COUNT(*) FROM ledger").fetchone()[0])}
        pred_cols = ["asof", "p_up", "position", "model_version", "model_confirmed", "up", "realized_return"]
        pred = frame[pred_cols].assign(asof=lambda d: d["asof"].dt.strftime("%Y-%m-%d")).iloc[:: max(1, len(frame) // 1200)] if len(frame) else frame
    return to_jsonable({
        "symbol": sc.symbol, "market": sc.market, "title": sc.title, "truth": sc.truth, "key": key, "seconds": round(time.time() - t_start, 1),
        "prediction_status_counts": statuses, "cycles": cycles, "health": timeline, "versions": versions,
        "events": [{k: e[k] for k in ("ts", "version_id", "event")} | {"detail": e["detail"]} for e in events if e["event"] != "cycle_started"],
        "strategy": strategy, "curves": curves, "integrity": integrity, "predictions": pred.to_dict("list") if len(frame) else {},
        "n_predictions": int(len(frame)), "final_health": _health_summary(cfg["end"], final),
    })


def tamper_checks(workdir: Path, asset: str) -> dict:
    """Une altération est-elle détectée ? Essais sur des COPIES (le laboratoire d'origine n'est pas touché)."""
    src = workdir / asset
    out = {}
    tmp = Path(tempfile.mkdtemp(prefix="mmlab_tamper_"))
    try:
        shutil.copytree(src / "validation" / "modeles", tmp / "modeles")
        files = sorted((tmp / "modeles" / "artifacts").rglob("*.joblib"))
        if files:
            data = bytearray(files[0].read_bytes())
            data[len(data) // 2] ^= 0xFF
            files[0].write_bytes(bytes(data))
            with ModelRegistry(tmp / "modeles", readonly=True) as reg:
                out["artefact_altere_detecte"] = len(reg.verify()) > 0
        shutil.copy(src / "prediction" / "predictions.sqlite", tmp / "predictions.sqlite")
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(tmp / "predictions.sqlite")) as con:
            row = con.execute("SELECT seq, payload FROM ledger WHERE kind='prediction' ORDER BY seq LIMIT 1").fetchone()
            if row:
                con.execute("UPDATE ledger SET payload=? WHERE seq=?", (row[1].replace('"p_up":', '"p_up":0.99,"_":'), row[0]))
                con.commit()
        out["prediction_modifiee_detectee"] = (not PaperLedger.verify_file(tmp / "predictions.sqlite")[0]) if row else None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def run_lifecycle_demo(out_dir, mode: str = "full", seed: int = 7, verbose: bool = True, keep_workspace: bool = False) -> dict:
    """Rejoue les trois scénarios et retourne le résultat (JSON) ; écrit `cycle_resultats.json` dans `out_dir`."""
    cfg = CONFIGS[mode]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    workdir = out / "espace_de_travail" if keep_workspace else Path(tempfile.mkdtemp(prefix="mmlab_cycle_"))
    if keep_workspace and workdir.exists():
        shutil.rmtree(workdir)
    universe = SyntheticUniverse(seed, "2012-01-02", cfg["end"])
    t0 = time.time()
    if verbose:
        print(f"Démonstration du cycle de vie ({mode}) : construction initiale au {cfg['build']}, fonctionnement simulé jusqu'au {cfg['end']}", flush=True)
    assets = [run_asset(sc, universe, cfg, workdir, verbose) for sc in scenarios(cfg["shift"])]
    tamper = tamper_checks(workdir, "CRYPTO_REGIME")
    result = {"mode": mode, "seed": seed, "config": cfg, "assets": assets, "tamper": tamper, "seconds": round(time.time() - t0, 1)}
    result = to_jsonable(result)
    (out / "cycle_resultats.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        from .lifecycle_report import render_lifecycle_report

        render_lifecycle_report(result, out / "rapport_cycle.html")
    except ImportError:  # pragma: no cover - matplotlib facultatif
        pass
    if not keep_workspace:
        shutil.rmtree(workdir, ignore_errors=True)
    return result
