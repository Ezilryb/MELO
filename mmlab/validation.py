"""Journal des essais, protocoles pré-enregistrés et consultations du test final (SQLite, ajout seul).

Le schéma est IDENTIQUE à celui de la 0.3.0 : l'interface lit ce fichier en lecture seule pendant un entraînement (tables `trials` et
`openings`) pour afficher la progression et la courbe en direct.

Étapes journalisées (`stage`) :
  inner_cv   — le modèle apprend : paliers de rounds (perte / AUC en validation) ;
  outer_wf   — validation glissante : un essai par pli et par candidat ;
  candidate  — un essai de stratégie COMPTÉ pour le Sharpe déflaté (le multiple testing se mesure ici) ;
  final_test — consultation de la fenêtre finale verrouillée (ou constat qu'elle reste fermée).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from datetime import datetime, timezone

import numpy as np

from .labeling import PredictionContract
from .protocol import CODE_PROTOCOL_VERSION

_SCHEMA = """
CREATE TABLE IF NOT EXISTS protocols (protocol_hash TEXT PRIMARY KEY, ts TEXT NOT NULL, contract_hash TEXT NOT NULL, definition TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS trials (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, study TEXT NOT NULL, instrument TEXT NOT NULL, protocol_hash TEXT NOT NULL,
    stage TEXT NOT NULL, name TEXT NOT NULL, config TEXT, windows TEXT, seed INTEGER, metrics TEXT, status TEXT NOT NULL, reason TEXT);
CREATE TABLE IF NOT EXISTS openings (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, instrument TEXT NOT NULL, contract_hash TEXT NOT NULL, protocol_hash TEXT NOT NULL,
    f_start TEXT NOT NULL, f_end TEXT NOT NULL, purpose TEXT, n_overlap INTEGER NOT NULL DEFAULT 0);
"""
STAGES = ("inner_cv", "outer_wf", "candidate", "final_test")
POOL_INSTRUMENT = "POOL"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def protocol_hash(contract: PredictionContract, policy: dict, code_protocol_version: str = CODE_PROTOCOL_VERSION) -> str:
    """Empreinte de la version du protocole : contrat + seuils + version du code de protocole."""
    payload = json.dumps({"contract": contract.as_dict(), "policy": policy, "code": code_protocol_version}, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class TrialLedger:
    """Journal en ajout seul. Ouvert en écriture par le modèle, en lecture seule par l'interface."""

    def __init__(self, path=":memory:", pace: float = 0.0):
        self.con = sqlite3.connect(str(path), timeout=5.0)
        self.con.executescript(_SCHEMA)
        self.pace = float(pace)  # cadence minimale (s) entre deux lignes : l'interface lit les 8 dernières lignes à chaque seconde
        self._last = 0.0

    def close(self) -> None:
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- protocoles ----------------------------------------------------------------------------------------------------
    def register_protocol(self, phash: str, contract_hash: str, definition: dict) -> None:
        with self.con:
            self.con.execute("INSERT OR IGNORE INTO protocols VALUES (?,?,?,?)", (phash, _now(), contract_hash, json.dumps(definition, default=_json_default, sort_keys=True)))

    def protocol_registered(self, phash: str) -> bool:
        return self.con.execute("SELECT 1 FROM protocols WHERE protocol_hash=?", (phash,)).fetchone() is not None

    # -- essais --------------------------------------------------------------------------------------------------------
    def record_trial(self, study: str, instrument: str, phash: str, stage: str, name: str, config: dict | None = None, windows: dict | None = None,
                     seed: int | None = None, metrics: dict | None = None, status: str = "kept", reason: str = "") -> int:
        if stage not in STAGES:
            raise ValueError(f"stage doit valoir l'un de {STAGES}")
        if status not in ("kept", "rejected", "abandoned"):
            raise ValueError("status doit valoir kept, rejected ou abandoned")
        if self.pace > 0:
            wait = self.pace - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
        with self.con:
            cur = self.con.execute(
                "INSERT INTO trials (ts, study, instrument, protocol_hash, stage, name, config, windows, seed, metrics, status, reason) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (_now(), study, instrument, phash, stage, name, json.dumps(config or {}, default=_json_default, sort_keys=True), json.dumps(windows or {}, default=_json_default), seed,
                 json.dumps(metrics or {}, default=_json_default), status, reason))
        self._last = time.monotonic()
        return int(cur.lastrowid)

    def trials(self, study: str | None = None, stage: str | None = None) -> list[dict]:
        q, args, cl = "SELECT id, ts, study, instrument, protocol_hash, stage, name, config, windows, seed, metrics, status, reason FROM trials", [], []
        if study is not None:
            cl.append("study=?")
            args.append(study)
        if stage is not None:
            cl.append("stage=?")
            args.append(stage)
        if cl:
            q += " WHERE " + " AND ".join(cl)
        keys = ("id", "ts", "study", "instrument", "protocol_hash", "stage", "name", "config", "windows", "seed", "metrics", "status", "reason")
        out = []
        for row in self.con.execute(q + " ORDER BY id", args).fetchall():
            d = dict(zip(keys, row))
            for k in ("config", "windows", "metrics"):
                d[k] = json.loads(d[k]) if d[k] else {}
            out.append(d)
        return out

    def count(self, study: str, stage: str = "candidate") -> int:
        return int(self.con.execute("SELECT COUNT(*) FROM trials WHERE study=? AND stage=?", (study, stage)).fetchone()[0])

    def sharpe_trials(self, study: str) -> list[float]:
        """Sharpe (par barre, non annualisés) de tous les essais de stratégie comptés dans l'étude : dispersion du Sharpe déflaté."""
        out = []
        for t in self.trials(study, "candidate"):
            v = t["metrics"].get("sr_bar")
            if v is not None and np.isfinite(v):
                out.append(float(v))
        return out

    # -- consultations du test final ---------------------------------------------------------------------------------------
    def openings(self, instrument: str) -> list[dict]:
        keys = ("id", "ts", "instrument", "contract_hash", "protocol_hash", "f_start", "f_end", "purpose", "n_overlap")
        rows = self.con.execute("SELECT id, ts, instrument, contract_hash, protocol_hash, f_start, f_end, purpose, n_overlap FROM openings WHERE instrument=? ORDER BY id",
                                (instrument,)).fetchall()
        return [dict(zip(keys, r)) for r in rows]

    def record_opening(self, instrument: str, contract_hash: str, phash: str, f_start: str, f_end: str, purpose: str = "décision") -> dict:
        """Inscrit une consultation de la fenêtre finale ; `n_overlap` = consultations antérieures qui chevauchent cette fenêtre (même instrument)."""
        prev = self.openings(instrument)
        s, e = str(f_start), str(f_end)
        n_overlap = sum(1 for o in prev if not (o["f_end"] < s or o["f_start"] > e))
        with self.con:
            cur = self.con.execute("INSERT INTO openings (ts, instrument, contract_hash, protocol_hash, f_start, f_end, purpose, n_overlap) VALUES (?,?,?,?,?,?,?,?)",
                                   (_now(), instrument, contract_hash, phash, s, e, purpose, n_overlap))
        return {"id": int(cur.lastrowid), "n_overlap": int(n_overlap), "previous": len(prev)}
