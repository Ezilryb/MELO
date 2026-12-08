"""Orchestration d'une requête.

    saisie « Bitcoin » ─► reconnaissance du marché ─► téléchargement Binance (dossier Téléchargements) ─► import + audit (pont)
        ─► prédiction du champion (pont, lecture seule) ─► verdict local ─► [relecture Mistral en mode Hors ligne] ─► réponse

Chaque étape émet un événement `{"type": "step", "text": ...}` pour la zone « Réflexion » du chat. Le pipeline ne dépend pas de Qt :
il est testable seul. Les erreurs attendues (marché inconnu, données inutilisables, pas de réseau) sont des `UserError` : un message
clair, jamais une trace technique.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from ..config import Settings, get_api_key
from . import binance, mistral
from .assets import extract_asset, safe_symbol, symbol_from_filename
from .extract import compact_stats, market_charts, study_charts
from .profiles import Profile
from .runner import BridgeError, BridgeRunner
from .store import ChatStore
from .verdict import build_verdict

Emit = Callable[[dict], None]


class UserError(Exception):
    """Erreur expliquée à l'utilisateur en une phrase, avec la marche à suivre."""


@dataclass
class Prepared:
    symbol: str
    label: str
    origin: str  # binance | csv | store
    file: str
    imp: dict  # résultat de la commande `import` du pont
    download: dict | None = None


def _noop(_: dict) -> None:
    return None


def _step(emit: Emit, text: str) -> None:
    emit({"type": "step", "text": text})


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def detect_format(path: str | Path) -> tuple[str, list[str]]:
    """Choisit l'analyseur du modèle d'après l'en-tête du CSV : retourne (format, options `--option`)."""
    try:
        first = Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()[0]
    except (OSError, IndexError) as e:
        raise UserError(f"Impossible de lire le fichier « {Path(path).name} » (vide ou inaccessible).") from e
    if first.count(";") > first.count(","):
        raise UserError("Le fichier utilise « ; » comme séparateur : réenregistre-le en CSV avec des virgules (colonnes Date, Open, High, Low, Close, Volume).")
    head = first.split(",")[0].strip()
    if head.isdigit():
        return "binance_klines", []
    cols = [c.strip().lower().replace(" ", "_") for c in first.split(",")]
    if {"adj_close", "stock_splits", "dividends"} & set(cols):
        return "yahoo", []
    for dc in ("date", "datetime", "time", "timestamp"):
        if dc in cols:
            return "generic", [f"date_col={dc}"]
    raise UserError("Colonnes non reconnues : il faut une colonne de dates (Date, Time…) et Open, High, Low, Close. Colonnes trouvées : " + ", ".join(cols[:10]))


def ledger_progress(ledger_path: str | Path, since_id: int = 0) -> dict:
    """Lit (en lecture seule) le journal des essais du protocole pour suivre un entraînement en cours. Silencieux si indisponible."""
    out = {"trials": 0, "by_stage": {}, "last": [], "max_id": since_id, "openings": 0}
    p = Path(ledger_path)
    if not p.exists():
        return out
    try:
        con = sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True, timeout=1.0)
    except sqlite3.Error:
        return out
    try:
        rows = con.execute("SELECT id, stage, name, status, metrics FROM trials WHERE id>? ORDER BY id", (since_id,)).fetchall()
        for rid, stage, name, status, metrics in rows:
            out["by_stage"][stage] = out["by_stage"].get(stage, 0) + 1
            out["max_id"] = max(out["max_id"], rid)
        out["trials"] = len(rows)
        for rid, stage, name, status, metrics in rows[-8:]:
            try:
                m = json.loads(metrics or "{}")
            except ValueError:
                m = {}
            out["last"].append({"id": rid, "stage": stage, "name": name, "status": status, "auc": m.get("auc"), "sharpe": m.get("net_sharpe", m.get("sharpe"))})
        out["openings"] = con.execute("SELECT COUNT(*) FROM openings").fetchone()[0]
    except sqlite3.Error:
        pass
    finally:
        con.close()
    return out


class Pipeline:
    def __init__(self, settings: Settings, store: ChatStore, fetch: Callable[..., list[list]] | None = None,
                 mistral_post: Callable[..., dict] | None = None, api_key: Callable[[], str] = get_api_key):
        self.settings, self.store = settings, store
        self._fetch = fetch or binance.fetch_klines
        self._mistral_post = mistral_post or mistral._post
        self._api_key = api_key

    # -- outils -------------------------------------------------------------------------------------------------------
    def runner(self) -> BridgeRunner:
        root = self.settings.resolved_model_root()
        return BridgeRunner(self.settings.python_path, root or "")

    def _store_args(self, profile: Profile, symbol: str) -> list[str]:
        return ["--store", str(profile.store_dir()), "--workspace", str(profile.workspace_dir()), "--symbol", symbol, "--market", profile.model_market]

    def list_datasets(self, profile: Profile) -> list[dict]:
        out = []
        for f in sorted(profile.store_dir().glob("manifests/*.json")):
            try:
                m = json.loads(f.read_text(encoding="utf-8"))
                out.append({"symbol": m["symbol"], "n_rows": m["dataset"]["n_rows"], "start": str(m["dataset"]["start"])[:10], "end": str(m["dataset"]["end"])[:10],
                            "synthetic": m.get("synthetic", False), "source": m.get("source", ""), "collected_at": m.get("collected_at_utc", ""), "market": m.get("market")})
            except (OSError, ValueError, KeyError):
                continue
        return out

    def list_downloads(self) -> list[dict]:
        d = self.settings.downloads()
        if not d.exists():
            return []
        files = sorted(d.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [{"name": p.name, "path": str(p), "bytes": p.stat().st_size, "mtime": p.stat().st_mtime} for p in files]

    def openings_count(self, profile: Profile, symbol: str) -> int:
        """Combien de fois le test final de ce symbole a déjà été consulté dans l'espace de travail du modèle (lecture seule)."""
        lp = profile.workspace_dir() / "protocol_ledger.sqlite"
        if not lp.exists():
            return 0
        try:
            con = sqlite3.connect(lp.resolve().as_uri() + "?mode=ro", uri=True, timeout=1.0)
            try:
                return int(con.execute("SELECT COUNT(*) FROM openings WHERE instrument=?", (symbol,)).fetchone()[0])
            finally:
                con.close()
        except sqlite3.Error:
            return 0

    def model_status(self, profile: Profile, symbol: str) -> dict:
        return self.runner().run("status", self._store_args(profile, symbol))

    # -- préparation des données --------------------------------------------------------------------------------------
    def prepare(self, profile: Profile, text: str, csv_path: str | None, emit: Emit = _noop, cancel: threading.Event | None = None) -> Prepared:
        runner = self.runner()
        if csv_path:
            p = Path(csv_path)
            t = (text or "").strip()
            symbol = safe_symbol(t) if 0 < len(t) <= 16 and " " not in t else symbol_from_filename(p.stem)
            fmt, opts = detect_format(p)
            _step(emit, f"Fichier joint : {p.name} (format détecté : {fmt})")
            file, source, origin, download, label = str(p), f"Fichier fourni par l'utilisateur : {p.name}", "csv", None, symbol
            license_ = "Conditions du fournisseur du fichier : à respecter par l'utilisateur (non vérifié par le logiciel)"
        elif profile.can_auto_download:
            asset = extract_asset(text, self.settings.quote_asset)
            if asset is None:
                raise UserError(f"Je n'ai pas reconnu de marché dans « {text.strip()[:60]} ». Écris par exemple Bitcoin, ETH ou SOL/USDT.")
            _step(emit, f"Marché reconnu : {asset.label()}")
            _step(emit, "Téléchargement de l'historique quotidien sur Binance")
            try:
                dl = binance.download_daily(asset.symbol, self.settings.downloads(), progress=lambda s: _step(emit, s), fetch=self._fetch,
                                            cancelled=(cancel.is_set if cancel else None))
            except binance.UnknownSymbol as e:
                raise UserError(f"{e} Vérifie l'orthographe (exemples : Bitcoin, ETH, SOL/USDT).") from e
            except binance.BinanceError as e:
                raise UserError(str(e)) from e
            note = " (déjà téléchargé à l'identique)" if dl.reused else ""
            _step(emit, f"{dl.n_rows} bougies du {dl.first} au {dl.last}, enregistrées dans {dl.path}{note}")
            if dl.dropped_incomplete:
                _step(emit, "Bougie du jour en cours écartée : seules les barres terminées sont utilisées")
            symbol, fmt, opts, file, origin = asset.symbol, "binance_klines", [], str(dl.path), "binance"
            source, license_, label = binance.SOURCE_TEXT, binance.LICENSE_TEXT, asset.label()
            download = {"path": str(dl.path), "n_rows": dl.n_rows, "first": dl.first, "last": dl.last, "reused": dl.reused}
        else:
            raise UserError(f"Pas de téléchargement automatique pour le marché « {profile.market_label} » pour l'instant : "
                            "joins un fichier CSV avec le bouton « + » à gauche de la barre de saisie.")
        args = [*self._store_args(profile, symbol), "--file", file, "--format", fmt, "--source", source, "--license", license_, "--collected-at", now_iso()]
        for o in opts:
            args += ["--option", o]
        imp = runner.run("import", args, on_step=lambda s: _step(emit, s), cancel=cancel)
        if imp.get("verdict") == "NON_UTILISABLE":
            why = "; ".join(imp.get("blocking") or ["raison non détaillée"])
            raise UserError(f"Les données de {symbol} ne sont pas utilisables : {why}")
        _step(emit, f"Audit des données : {imp.get('verdict', '?').lower().replace('_', ' ')} ({imp.get('n_rows')} barres, {str(imp.get('start'))[:10]} → {str(imp.get('end'))[:10]})")
        return Prepared(symbol, label, origin, file, imp, download)

    def prepared_from_store(self, profile: Profile, symbol: str) -> Prepared:
        for d in self.list_datasets(profile):
            if d["symbol"] == symbol:
                imp = {"symbol": symbol, "n_rows": d["n_rows"], "start": d["start"], "end": d["end"], "verdict": "SYNTHETIQUE" if d["synthetic"] else "UTILISABLE", "reserves": [], "blocking": []}
                return Prepared(symbol, symbol, "store", "", imp)
        raise UserError(f"Aucun jeu de données « {symbol} » pour ce modèle : télécharge-le d'abord.")

    # -- chat : Hors ligne / Speed ------------------------------------------------------------------------------------
    def query(self, profile: Profile, mode: str, text: str, csv_path: str | None = None, emit: Emit = _noop, cancel: threading.Event | None = None) -> dict:
        t0 = time.time()
        steps: list[str] = []

        def rec(ev: dict) -> None:
            if ev.get("type") == "step":
                steps.append(ev["text"])
            emit(ev)

        prep = self.prepare(profile, text, csv_path, rec, cancel)
        _step(rec, "Interrogation du modèle")
        pred = self.runner().run("predict", self._store_args(profile, prep.symbol), on_step=lambda s: _step(rec, s), cancel=cancel)
        verdict = build_verdict(pred, prep.symbol, profile.name, prep.imp)
        _step(rec, f"Résultat du modèle : {verdict.headline.lower()}")
        review = None
        if mode == "offline":
            _step(rec, "Relecture et mise en forme par Mistral")
            review = mistral.review(verdict, self._api_key(), self.settings.mistral_model, post=self._mistral_post)
            _step(rec, "Relecture Mistral : " + ("conforme" if review.ok else f"non appliquée ({review.note})"))
        else:
            _step(rec, "Mode Speed : pas d'appel à Mistral, pas de seconde vérification")
        charts = market_charts(pred) + study_charts(profile.studies_dir() / prep.symbol)
        flagged = bool(verdict.errors) or bool(review and review.error_flag)
        return {"kind": "prediction", "mode": mode, "symbol": prep.symbol, "asset": prep.label, "profile": profile.name, "market": profile.market_label,
                "verdict": verdict.to_dict(), "review": review.to_dict() if review else None, "error_flag": flagged, "steps": steps, "charts": charts,
                "download": prep.download, "audit": {k: prep.imp.get(k) for k in ("verdict", "reserves", "blocking", "n_rows", "start", "end")},
                "prediction": {k: pred.get(k) for k in ("asof", "model_version", "hash", "already_recorded", "disclaimer")}, "seconds": round(time.time() - t0, 1)}

    # -- entraînement -------------------------------------------------------------------------------------------------
    def train(self, profile: Profile, text: str, csv_path: str | None = None, emit: Emit = _noop, cancel: threading.Event | None = None,
              final_bars: int | None = None, fast: bool | None = None, existing_symbol: str | None = None) -> dict:
        t0, started = time.time(), now_iso()
        fb = int(final_bars or self.settings.final_bars)
        fast = self.settings.fast_training if fast is None else fast
        prep = self.prepared_from_store(profile, existing_symbol) if existing_symbol else self.prepare(profile, text, csv_path, emit, cancel)
        ledger = profile.workspace_dir() / "protocol_ledger.sqlite"
        base = ledger_progress(ledger)["max_id"]
        _step(emit, f"Entraînement de « {profile.name} » sur {prep.symbol} (test final : {fb} barres, protocole {'allégé' if fast else 'complet'})")
        info: dict = {}

        def on_event(ev: dict) -> None:
            if ev.get("event") == "started":
                info.update(ev)
                emit({"type": "started", "key": ev.get("key"), "n_bars": ev.get("n_bars")})

        def tick() -> None:
            emit({"type": "progress", "elapsed": time.time() - t0, **ledger_progress(ledger, base)})

        args = [*self._store_args(profile, prep.symbol), "--final-bars", str(fb)] + (["--fast"] if fast else [])
        res = self.runner().run("train", args, on_step=lambda s: _step(emit, s), on_event=on_event, tick=tick, tick_every=1.0, cancel=cancel)
        tick()
        sdir = res.get("dir")
        stats = compact_stats(sdir)
        self.store.add_training_run(profile.id, prep.symbol, started, time.time() - t0, int(res.get("n_bars") or 0), str(res.get("status")), str(res.get("decision")),
                                    res.get("version_id"), str(sdir or ""), stats)
        return {"kind": "training", "mode": "training", "symbol": prep.symbol, "asset": prep.label, "profile": profile.name, "market": profile.market_label, "result": res,
                "stats": stats, "charts": study_charts(sdir), "audit": {k: prep.imp.get(k) for k in ("verdict", "reserves", "blocking", "n_rows", "start", "end")},
                "download": prep.download, "seconds": round(time.time() - t0, 1), "final_bars": fb, "fast": bool(fast)}

    # -- entraînement du modèle commun (tous les marchés du dépôt) ---------------------------------------------------
    def panel_datasets(self, profile: Profile) -> list[dict]:
        """Jeux de données du dépôt qui entreront dans le modèle commun (le pont écarte en plus les stablecoins)."""
        return [d for d in self.list_datasets(profile) if not d.get("synthetic") and d.get("market") in (None, profile.model_market)]

    def train_panel(self, profile: Profile, emit: Emit = _noop, cancel: threading.Event | None = None, final_bars: int | None = None, fast: bool | None = None) -> dict:
        t0, started = time.time(), now_iso()
        fb = int(final_bars or self.settings.final_bars)
        fast = self.settings.fast_training if fast is None else fast
        found = self.panel_datasets(profile)
        if len(found) < 3:
            raise UserError(f"Le modèle commun a besoin d'au moins 3 marchés téléchargés pour « {profile.name} » ({len(found)} trouvé(s)). "
                            "Télécharge d'abord d'autres marchés (Bitcoin, ETH, SOL…) dans l'onglet Données.")
        ledger = profile.workspace_dir() / "protocol_ledger.sqlite"
        base = ledger_progress(ledger)["max_id"]
        _step(emit, f"Entraînement du modèle commun de « {profile.name} » sur {len(found)} marchés du dépôt (test final : {fb} barres, protocole {'allégé' if fast else 'complet'})")

        def on_event(ev: dict) -> None:
            if ev.get("event") == "started":
                emit({"type": "started", "key": ev.get("key"), "n_bars": ev.get("n_bars")})

        def tick() -> None:
            emit({"type": "progress", "elapsed": time.time() - t0, **ledger_progress(ledger, base)})

        args = ["--store", str(profile.store_dir()), "--workspace", str(profile.workspace_dir()), "--market", profile.model_market, "--final-bars", str(fb)] + (["--fast"] if fast else [])
        res = self.runner().run("train-panel", args, on_step=lambda s: _step(emit, s), on_event=on_event, tick=tick, tick_every=1.0, cancel=cancel)
        tick()
        sdir = res.get("dir")
        blocked = bool(res.get("blocked"))
        stats = {} if blocked else compact_stats(sdir)  # un essai refusé n'affiche pas les chiffres de l'étude précédente
        used = (res.get("universe") or {}).get("used") or []
        self.store.add_training_run(profile.id, str(res.get("symbol")), started, time.time() - t0, int(res.get("n_bars") or 0), str(res.get("status")), str(res.get("decision")),
                                    res.get("version_id"), str(sdir or ""), stats)
        return {"kind": "training", "mode": "training", "panel": True, "symbol": res.get("symbol"), "asset": f"Modèle commun · {len(used)} marchés", "profile": profile.name,
                "market": profile.market_label, "result": res, "stats": stats, "charts": [] if blocked else study_charts(sdir),
                "audit": {"verdict": "MODELE_COMMUN", "reserves": [], "blocking": [], "n_rows": res.get("n_bars"), "start": (res.get("universe") or {}).get("start"),
                          "end": (res.get("universe") or {}).get("end")},
                "download": None, "seconds": round(time.time() - t0, 1), "final_bars": fb, "fast": bool(fast)}


__all__ = ["Pipeline", "UserError", "BridgeError", "Prepared", "detect_format", "ledger_progress"]
