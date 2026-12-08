#!/usr/bin/env python3
"""Pont entre l'interface et MMLab 0.3.0.

Ce fichier est NEUF : il appelle l'API Python du modèle sans modifier aucun de ses fichiers. L'interface le lance dans un processus
caché (sans console) ; il répond par des lignes JSON sur la sortie standard :

    {"event": "step",   "message": "..."}                 progression lisible
    {"event": "started", "key": "...", "ledger": "..."}   (train) le journal des essais peut être suivi en direct
    {"event": "result", "data": {...}}                    résultat final (toujours la dernière ligne en cas de succès)
    {"event": "error",  "message": "...", "trace": "..."} échec

Commandes : ping · import · train · train-panel · predict · status.   Usage : python mmlab_bridge.py <commande> --model-root <dossier> [options]
Tout ce que le modèle ou ses bibliothèques impriment est détourné vers la sortie d'erreur, pour que la sortie standard reste du JSON pur.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import traceback
import warnings

REAL_OUT = sys.stdout
try:
    REAL_OUT.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass
sys.stdout = sys.stderr  # les impressions parasites ne polluent jamais le canal JSON
warnings.simplefilter("ignore")


def emit(**kw) -> None:
    REAL_OUT.write(json.dumps(kw, ensure_ascii=False, default=str) + "\n")
    REAL_OUT.flush()


def step(message: str) -> None:
    emit(event="step", message=message)


def clean(obj):
    """JSON strict : NaN et infinis deviennent null, les types numpy/pandas deviennent des types Python."""
    from mmlab.registry import to_jsonable

    return to_jsonable(obj)


def _opts(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k] = True if v == "true" else False if v == "false" else (int(v) if v.lstrip("-").isdigit() else v)
    return out


def _manifest(store: pathlib.Path, symbol: str) -> pathlib.Path:
    return store / "manifests" / f"{symbol}.json"


# ---------------------------------------------------------------------------------------------------------------------
def cmd_ping(a) -> dict:
    import numpy
    import pandas
    import sklearn

    import mmlab
    from mmlab.markets import available_markets

    return {"mmlab": mmlab.__version__, "python": sys.version.split()[0], "numpy": numpy.__version__, "pandas": pandas.__version__,
            "scikit_learn": sklearn.__version__, "markets": available_markets()}


def cmd_import(a) -> dict:
    from mmlab.real_data import audit_dataset, ingest, rebuild_dataset, write_data_audit
    from mmlab.real_data.ingest import sha256_file

    store = pathlib.Path(a.store)
    mpath = _manifest(store, a.symbol)
    src = pathlib.Path(a.file)
    audit_dir = store / "audit" / a.symbol
    unchanged = False
    if mpath.exists():
        old = json.loads(mpath.read_text(encoding="utf-8"))
        if old.get("raw", {}).get("sha256") == sha256_file(src) and (audit_dir / "data_audit.json").exists() and old.get("market") == a.market:
            unchanged = True
    if unchanged:
        step("Fichier déjà importé à l'identique : audit existant conservé")
        m = json.loads(mpath.read_text(encoding="utf-8"))
        aj = json.loads((audit_dir / "data_audit.json").read_text(encoding="utf-8"))
        audit = aj[0] if isinstance(aj, list) else (aj.get("audits", [aj])[0] if isinstance(aj, dict) and "audits" in aj else aj)
    else:
        step("Importation du fichier (copie sous empreinte SHA-256, manifeste)")
        res = ingest(src, a.symbol, a.market, a.format, a.source, a.license, store, a.collected_at, a.adjustment_note, _opts(a.option), synthetic=a.synthetic)
        m, ds = res["manifest"], res["dataset"]
        step("Audit des données (qualité, disponibilité, suffisance)")
        audit = audit_dataset(ds, m)
        write_data_audit(audit_dir, [audit])
    return clean({
        "symbol": a.symbol, "market": m["market"], "n_rows": m["dataset"]["n_rows"], "start": m["dataset"]["start"], "end": m["dataset"]["end"],
        "data_hash": m["dataset"]["data_hash"], "verdict": audit.get("verdict"), "blocking": audit.get("blocking", []), "reserves": audit.get("reserves", []),
        "unchanged": unchanged, "audit_html": str(audit_dir / "data_audit.html"), "audit_json": str(audit_dir / "data_audit.json"), "manifest": str(mpath),
        "source": m.get("source"), "synthetic": m.get("synthetic", False), "raw_sha256": m["raw"]["sha256"],
    })


def _contract(ds, symbol: str, horizon: int):
    from mmlab.labeling import PredictionContract

    return PredictionContract(ds.market.name, symbol, horizon=horizon)


def cmd_train(a) -> dict:
    from mmlab.cycle_v3 import open_workspace, run_cycle_v3
    from mmlab.feature_engineering import model_key
    from mmlab.protocol import ProtocolPolicy
    from mmlab.real_data import rebuild_dataset
    from mmlab.reports import training_report, validation_report

    store, ws = pathlib.Path(a.store), pathlib.Path(a.workspace)
    mpath = _manifest(store, a.symbol)
    if not mpath.exists():
        raise FileNotFoundError(f"jeu de données « {a.symbol} » absent du dépôt : importe-le d'abord ({mpath})")
    t0 = time.time()
    step("Reconstruction du jeu de données depuis le fichier brut")
    ds = rebuild_dataset(mpath, store)
    contract = _contract(ds, a.symbol, a.horizon)
    key = model_key(ds.market.name, a.symbol, contract.label_spec())
    policy = ProtocolPolicy.fast(final_test_bars=a.final_bars) if a.fast else ProtocolPolicy(final_test_bars=a.final_bars)
    reg, ledger = open_workspace(ws)
    emit(event="started", key=key, ledger=str(ws / "protocol_ledger.sqlite"), n_bars=int(len(ds.bars)), fast=bool(a.fast), final_bars=int(a.final_bars))
    step(f"Protocole lancé sur {len(ds.bars)} barres ({'allégé' if a.fast else 'complet'}) : développement, criblage, test final verrouillé")
    try:
        out = run_cycle_v3(reg, ds, contract, policy, ledger, family_size=1)
    finally:
        reg.close()
        ledger.close()
    res = out["result"]
    sdir = ws / "studies" / a.symbol
    sdir.mkdir(parents=True, exist_ok=True)
    step("Écriture des rapports d'apprentissage et de validation")
    tp, tj = training_report(res, sdir)
    vp, vj = validation_report(res, sdir)
    result = clean({
        "key": key, "symbol": a.symbol, "market": ds.market.name, "status": out["status"], "decision": out["decision"], "explanation": out.get("explanation", ""),
        "reasons": out.get("reasons", []), "version_id": out.get("version_id"), "champion_before": out.get("champion_before"), "champion_after": out.get("champion_after"),
        "n_bars": int(len(ds.bars)), "seconds": round(time.time() - t0, 1), "fast": bool(a.fast), "final_bars": int(a.final_bars), "dir": str(sdir),
        "reports": {"training_html": str(tp), "training_json": str(tj), "validation_html": str(vp), "validation_json": str(vj)},
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    (sdir / "train_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def cmd_train_panel(a) -> dict:
    """Modèle commun : un seul apprentissage sur TOUS les jeux de données du marché présents dans le dépôt (au moins 3), hors stablecoins."""
    from mmlab.panel import PanelPolicy, is_stablecoin, run_panel, write_report
    from mmlab.real_data import rebuild_dataset
    from mmlab.validation import TrialLedger

    store, ws = pathlib.Path(a.store), pathlib.Path(a.workspace)
    market = a.market or "crypto"
    t0 = time.time()
    datasets, skipped = {}, {}
    step("Lecture des jeux de données du dépôt")
    for mp in sorted((store / "manifests").glob("*.json")):
        try:
            man = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        sym = str(man.get("symbol", mp.stem))
        if man.get("market") not in (None, market) or man.get("synthetic"):
            continue
        if market == "crypto" and is_stablecoin(sym):
            skipped[sym] = "écarté : stablecoin (prix sans dynamique de marché)"
            continue
        try:
            datasets[sym] = rebuild_dataset(mp, store)
        except Exception as exc:  # noqa: BLE001 - un jeu illisible n'arrête pas l'étude, il est listé avec sa raison
            skipped[sym] = f"illisible : {type(exc).__name__} : {exc}"
    ws.mkdir(parents=True, exist_ok=True)
    policy = PanelPolicy.fast(final_test_bars=a.final_bars) if a.fast else PanelPolicy(final_test_bars=a.final_bars)
    ledger_path = ws / "protocol_ledger.sqlite"
    key = f"{market}:PANEL"
    emit(event="started", key=key, ledger=str(ledger_path), n_bars=max((len(d.bars) for d in datasets.values()), default=0), fast=bool(a.fast), final_bars=int(a.final_bars),
         n_assets=len(datasets))
    step(f"Modèle commun lancé sur {len(datasets)} marchés ({'allégé' if a.fast else 'complet'}) : développement, criblage, test final verrouillé")
    ledger = TrialLedger(ledger_path)
    try:
        res = run_panel(datasets, None, policy, ledger)
    finally:
        ledger.close()
    sdir = ws / "studies" / f"{market.upper()}_PANEL"
    rep = res.report
    rep.setdefault("universe", {}).setdefault("excluded", {}).update(skipped)
    blocked = "LOCKED_TEST_BLOCKED" in (rep.get("reasons") or [])
    keep_previous = blocked and (sdir / "validation_summary.json").exists()  # un nouvel essai refusé n'écrase jamais l'étude précédente
    if keep_previous:
        step("Test final déjà consulté : l'étude précédente est conservée")
        paths = {"html": str(sdir / "panel_report.html"), "training": str(sdir / "training_report.json"), "summary": str(sdir / "validation_summary.json")}
    else:
        step("Écriture des rapports d'apprentissage et de validation")
        paths = write_report(res, sdir)
    if res.promoted and res.bundle is not None:
        import joblib

        (ws / "panel").mkdir(parents=True, exist_ok=True)
        joblib.dump(res.bundle, ws / "panel" / "panel_bundle.joblib")
    result = clean({
        "key": key, "symbol": f"{market.upper()}_PANEL", "market": market, "panel": True, "status": res.status, "decision": "promoted" if res.promoted else "rejected",
        "explanation": rep.get("explanation", ""), "reasons": rep.get("reasons", []), "version_id": None, "champion_before": None, "champion_after": None,
        "n_bars": int((rep.get("split") or {}).get("n_bars") or max((len(d.bars) for d in datasets.values()), default=0)), "n_assets": len(rep.get("universe", {}).get("used") or []),
        "universe": rep.get("universe", {}), "seconds": round(time.time() - t0, 1), "fast": bool(a.fast), "final_bars": int(a.final_bars), "dir": str(sdir),
        "reports": {"training_html": paths["html"], "training_json": paths["training"], "validation_html": paths["html"], "validation_json": paths["summary"]},
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    result["blocked"] = blocked
    if not keep_previous:
        (sdir / "train_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def _last_study(ws: pathlib.Path, symbol: str):
    f = ws / "studies" / symbol / "train_result.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _series(frame, col: str, n: int) -> list:
    s = frame[col].dropna().tail(n) if col in frame else []
    return [[str(i.date()) if hasattr(i, "date") else str(i), float(v)] for i, v in zip(getattr(s, "index", []), getattr(s, "values", []))]


def cmd_predict(a) -> dict:
    from mmlab.feature_engineering import model_key
    from mmlab.model_registry import ModelRegistry
    from mmlab.predict import PredictionEngine, score_frame
    from mmlab.real_data import rebuild_dataset
    from mmlab.registry import PaperLedger

    store, ws = pathlib.Path(a.store), pathlib.Path(a.workspace)
    mpath = _manifest(store, a.symbol)
    if not mpath.exists():
        raise FileNotFoundError(f"jeu de données « {a.symbol} » absent du dépôt : télécharge ou importe-le d'abord")
    step("Reconstruction du jeu de données")
    ds = rebuild_dataset(mpath, store)
    key = model_key(ds.market.name, a.symbol, _contract(ds, a.symbol, a.horizon).label_spec())
    base = {"key": key, "symbol": a.symbol, "market": ds.market.name, "n_bars": int(len(ds.bars)), "last_study": _last_study(ws, a.symbol),
            "closes": [[str(i.date()), float(v)] for i, v in ds.bars["close"].tail(180).items()], "data_quality": ds.quality.summary(),
            "bars30": [[str(i.date()), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume)] for i, r in ds.bars.tail(30).iterrows()]}
    reg_dir = ws / "registry"
    if not (reg_dir / "registry.sqlite").exists():
        return clean({**base, "status": "no_champion", "message": "aucun modèle n'a été entraîné pour ce marché dans cet espace de travail", "champion": None})
    reg = ModelRegistry(reg_dir, readonly=True)
    try:
        led = PaperLedger(ws / "paper.sqlite")
        try:
            step("Calcul de la prédiction avec le modèle champion (lecture seule)")
            eng = PredictionEngine(reg, led)
            pred = eng.predict(ds, key)
            champion = reg.champion(key)
            if pred.get("status") == "already_recorded":
                frame = led.frame("prediction", key)
                row = frame[frame["hash"] == pred.get("hash")]
                if len(row):
                    rec = {k: v for k, v in row.iloc[-1].to_dict().items() if k not in ("seq", "ts_utc", "kind", "strategy_id")}
                    pred = {**rec, "status": "ok", "already_recorded": True, "hash": pred.get("hash")}
            p_series = []
            if champion is not None:
                art = reg.load(champion["version_id"])
                fr = score_frame(art, ds.bars, ds.market)
                col = "p_up_calibrated" if "p_up_calibrated" in fr else "p_up"
                p_series = _series(fr, col, 90)
            return clean({**base, **pred, "status": pred.get("status"), "champion": champion, "p_series": p_series})
        finally:
            led.close()
    finally:
        reg.close()


def cmd_status(a) -> dict:
    from mmlab.feature_engineering import model_key
    from mmlab.model_registry import ModelRegistry
    from mmlab.validation import TrialLedger

    store, ws = pathlib.Path(a.store), pathlib.Path(a.workspace)
    out: dict = {"symbol": a.symbol, "champion": None, "versions": [], "openings": [], "trials": 0}
    mpath = _manifest(store, a.symbol)
    key = None
    if mpath.exists():
        from mmlab.real_data import rebuild_dataset

        ds = rebuild_dataset(mpath, store)
        key = model_key(ds.market.name, a.symbol, _contract(ds, a.symbol, a.horizon).label_spec())
        out["key"], out["n_bars"] = key, int(len(ds.bars))
    if key and (ws / "registry" / "registry.sqlite").exists():
        reg = ModelRegistry(ws / "registry", readonly=True)
        try:
            out["champion"] = reg.champion(key)
            out["versions"] = [{k: v for k, v in x.items() if k in ("version_id", "version_no", "stage", "confirmed", "created_at")} for x in reg.versions(key)]
        finally:
            reg.close()
    lp = ws / "protocol_ledger.sqlite"
    if lp.exists():
        led = TrialLedger(lp)
        try:
            out["openings"] = led.openings(a.symbol)
            if key:
                out["trials"] = led.count(key)
        finally:
            led.close()
    out["last_study"] = _last_study(ws, a.symbol)
    return clean(out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mmlab_bridge")
    p.add_argument("command", choices=["ping", "import", "train", "train-panel", "predict", "status"])
    p.add_argument("--model-root", required=True, help="dossier qui contient `mmlab/`")
    p.add_argument("--store")
    p.add_argument("--workspace")
    p.add_argument("--symbol")
    p.add_argument("--market")
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--file")
    p.add_argument("--format", default="binance_klines")
    p.add_argument("--source", default="")
    p.add_argument("--license", default="")
    p.add_argument("--collected-at", default=None)
    p.add_argument("--adjustment-note", default="")
    p.add_argument("--option", action="append", default=[])
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--final-bars", type=int, default=500)
    p.add_argument("--fast", action="store_true")
    return p


COMMANDS = {"ping": cmd_ping, "import": cmd_import, "train": cmd_train, "train-panel": cmd_train_panel, "predict": cmd_predict, "status": cmd_status}
REQUIRED = {"import": ("store", "symbol", "market", "file"), "train": ("store", "workspace", "symbol"), "train-panel": ("store", "workspace", "market"), "predict": ("store", "workspace", "symbol"),
            "status": ("store", "workspace", "symbol"), "ping": ()}


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        miss = [r for r in REQUIRED[a.command] if getattr(a, r) in (None, "")]
        if miss:
            raise SystemExit(f"arguments manquants pour {a.command} : {', '.join('--' + m for m in miss)}")
        sys.path.insert(0, str(pathlib.Path(a.model_root).resolve()))
        emit(event="result", data=COMMANDS[a.command](a))
        return 0
    except SystemExit as e:
        emit(event="error", message=str(e.code if e.code not in (None, 0) else "arguments invalides"), trace="")
        return 2
    except BaseException as e:  # noqa: BLE001
        emit(event="error", message=f"{type(e).__name__} : {e}", trace=traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
