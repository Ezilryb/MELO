"""Traçabilité : journal d'expériences et registre de signaux en simulation prospective.

* ExperimentRegistry : chaque expérience est PRÉ-ENREGISTRÉE (configuration figée et hachée AVANT
  d'observer le résultat), puis complétée. Le nombre d'essais alimente le Sharpe déflaté ; le nombre de
  « regards » sur le jeu de test final de chaque jeu de données est compté.
* PaperLedger : registre en ajout seul dont chaque ligne est chaînée à la précédente par un hachage.
  Modifier ou supprimer une ligne passée casse la chaîne : la vérification le détecte.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import mmlab


def to_jsonable(obj):
    """Convertit récursivement numpy/pandas en types JSON (NaN et infinis -> null)."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, pd.DataFrame):
        return to_jsonable(obj.to_dict("records"))
    if isinstance(obj, pd.Series):
        return to_jsonable({str(k): v for k, v in obj.items()})
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    return obj


def canonical_json(obj) -> str:
    return json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def code_fingerprint() -> str:
    """Empreinte du code source du paquet : relie chaque résultat à la version exacte qui l'a produit."""
    h = hashlib.sha256()
    for p in sorted(Path(mmlab.__file__).parent.glob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ExperimentRegistry:
    def __init__(self, path=":memory:"):
        self.con = sqlite3.connect(str(path))
        self.con.executescript(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT, study TEXT NOT NULL, market TEXT, symbol TEXT, model TEXT,
                status TEXT NOT NULL, created_at TEXT NOT NULL, completed_at TEXT,
                config_json TEXT NOT NULL, config_hash TEXT NOT NULL, code_version TEXT, data_hash TEXT,
                metrics_json TEXT, verdict_json TEXT, error TEXT);
            CREATE TABLE IF NOT EXISTS holdout_looks (
                id INTEGER PRIMARY KEY AUTOINCREMENT, market TEXT, symbol TEXT, data_hash TEXT,
                experiment_id INTEGER, ts TEXT);
            """
        )

    def close(self) -> None:
        """Ferme la connexion (indispensable sous Windows pour pouvoir supprimer ou déplacer le fichier)."""
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @staticmethod
    def config_hash(config: dict) -> str:
        return hashlib.sha256(canonical_json(config).encode()).hexdigest()[:16]

    def register(self, study: str, market: str, symbol: str, model: str, config: dict) -> int:
        """Pré-enregistre l'expérience AVANT tout calcul de résultat."""
        cur = self.con.execute(
            "INSERT INTO experiments (study, market, symbol, model, status, created_at, config_json, config_hash, code_version)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (study, market, symbol, model, "registered", _now(), canonical_json(config), self.config_hash(config), code_fingerprint()),
        )
        self.con.commit()
        return int(cur.lastrowid)

    def complete(self, exp_id: int, config_used: dict, data_hash: str, metrics: dict) -> None:
        """Clôt l'expérience ; refuse si la configuration utilisée diffère de celle pré-enregistrée."""
        registered = self.con.execute("SELECT config_hash FROM experiments WHERE id=?", (exp_id,)).fetchone()[0]
        if self.config_hash(config_used) != registered:
            raise ValueError(f"Expérience {exp_id} : configuration modifiée après pré-enregistrement")
        self.con.execute(
            "UPDATE experiments SET status='completed', completed_at=?, data_hash=?, metrics_json=? WHERE id=?",
            (_now(), data_hash, canonical_json(metrics), exp_id),
        )
        self.con.commit()

    def fail(self, exp_id: int, error: str) -> None:
        self.con.execute("UPDATE experiments SET status='failed', completed_at=?, error=? WHERE id=?", (_now(), error, exp_id))
        self.con.commit()

    def set_verdict(self, exp_id: int, verdict: dict) -> None:
        self.con.execute("UPDATE experiments SET verdict_json=? WHERE id=?", (canonical_json(verdict), exp_id))
        self.con.commit()

    def count_trials(self, study: str) -> int:
        """Nombre d'essais de l'étude, échecs compris : c'est le N du Sharpe déflaté."""
        return int(self.con.execute("SELECT COUNT(*) FROM experiments WHERE study=?", (study,)).fetchone()[0])

    def log_holdout_look(self, market: str, symbol: str, data_hash: str, exp_id: int) -> None:
        self.con.execute("INSERT INTO holdout_looks (market, symbol, data_hash, experiment_id, ts) VALUES (?,?,?,?,?)",
                         (market, symbol, data_hash, exp_id, _now()))
        self.con.commit()

    def holdout_looks(self, market: str, symbol: str, data_hash: str) -> int:
        """Nombre de fois où le jeu de test final de ces données a été consulté."""
        q = "SELECT COUNT(*) FROM holdout_looks WHERE market=? AND symbol=? AND data_hash=?"
        return int(self.con.execute(q, (market, symbol, data_hash)).fetchone()[0])

    def get(self, exp_id: int) -> dict:
        cur = self.con.execute("SELECT * FROM experiments WHERE id=?", (exp_id,))
        cols = [c[0] for c in cur.description]
        row = cur.fetchone()
        if row is None:
            raise KeyError(exp_id)
        d = dict(zip(cols, row))
        for k in ("config_json", "metrics_json", "verdict_json"):
            d[k] = json.loads(d[k]) if d[k] else None
        return d

    def list(self, study: str) -> list[dict]:
        ids = [r[0] for r in self.con.execute("SELECT id FROM experiments WHERE study=? ORDER BY id", (study,))]
        return [self.get(i) for i in ids]


class PaperLedger:
    """Registre chaîné en ajout seul des signaux produits par une stratégie FIGÉE, puis de leurs résultats."""

    GENESIS = "0" * 64

    def __init__(self, path=":memory:"):
        self.con = sqlite3.connect(str(path))
        self.con.execute(
            "CREATE TABLE IF NOT EXISTS ledger (seq INTEGER PRIMARY KEY AUTOINCREMENT, ts_utc TEXT NOT NULL, kind TEXT NOT NULL,"
            " strategy_id TEXT NOT NULL, payload TEXT NOT NULL, prev_hash TEXT NOT NULL, hash TEXT NOT NULL)"
        )

    def close(self) -> None:
        """Ferme la connexion (indispensable sous Windows pour pouvoir supprimer ou déplacer le fichier)."""
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @staticmethod
    def _hash(prev: str, ts: str, kind: str, strategy_id: str, payload: str) -> str:
        return hashlib.sha256("|".join((prev, ts, kind, strategy_id, payload)).encode()).hexdigest()

    def _last_hash(self) -> str:
        row = self.con.execute("SELECT hash FROM ledger ORDER BY seq DESC LIMIT 1").fetchone()
        return row[0] if row else self.GENESIS

    def _append(self, kind: str, strategy_id: str, payload: dict) -> str:
        prev, ts, body = self._last_hash(), _now(), canonical_json(payload)
        h = self._hash(prev, ts, kind, strategy_id, body)
        self.con.execute("INSERT INTO ledger (ts_utc, kind, strategy_id, payload, prev_hash, hash) VALUES (?,?,?,?,?,?)",
                         (ts, kind, strategy_id, body, prev, h))
        self.con.commit()
        return h

    def record_signal(self, strategy_id: str, symbol: str, asof, position: float, meta: dict | None = None) -> str:
        return self._append("signal", strategy_id, {"symbol": symbol, "asof": pd.Timestamp(asof).isoformat(), "position": float(position), **(meta or {})})

    def record_outcome(self, strategy_id: str, signal_hash: str, symbol: str, asof, net_return: float) -> str:
        return self._append("outcome", strategy_id, {"signal_hash": signal_hash, "symbol": symbol, "asof": pd.Timestamp(asof).isoformat(), "net_return": float(net_return)})

    _SELECT_ALL = "SELECT seq, ts_utc, kind, strategy_id, payload, prev_hash, hash FROM ledger ORDER BY seq"

    @classmethod
    def _verify_rows(cls, rows) -> tuple[bool, int | None]:
        prev = cls.GENESIS
        for seq, ts, kind, sid, payload, p, h in rows:
            if p != prev or cls._hash(prev, ts, kind, sid, payload) != h:
                return False, int(seq)
            prev = h
        return True, None

    def verify(self) -> tuple[bool, int | None]:
        """(chaîne intacte ?, numéro de la première ligne altérée)."""
        return self._verify_rows(self.con.execute(self._SELECT_ALL).fetchall())

    @classmethod
    def verify_file(cls, path) -> tuple[bool, int | None]:
        """Vérifie un fichier de registre sans conserver de connexion ouverte."""
        with closing(sqlite3.connect(str(path))) as con:
            return cls._verify_rows(con.execute(cls._SELECT_ALL).fetchall())

    # -- prédictions probabilistes (environnement de prédiction) ---------------------------------
    def record_prediction(self, key: str, payload: dict) -> str:
        """Inscrit une PRÉDICTION (probabilité, horizon, version du modèle...) avant que son résultat soit connu."""
        return self._append("prediction", key, payload)

    def record_prediction_outcome(self, key: str, prediction_hash: str, payload: dict) -> str:
        """Inscrit le résultat réalisé d'une prédiction passée. La prédiction elle-même n'est jamais modifiée."""
        return self._append("prediction_outcome", key, {"prediction_hash": prediction_hash, **payload})

    def frame(self, kind: str | None = None, strategy_id: str | None = None) -> pd.DataFrame:
        q, args = "SELECT seq, ts_utc, kind, strategy_id, payload, hash FROM ledger", []
        clauses = []
        if kind is not None:
            clauses.append("kind=?")
            args.append(kind)
        if strategy_id is not None:
            clauses.append("strategy_id=?")
            args.append(strategy_id)
        if clauses:
            q += " WHERE " + " AND ".join(clauses)
        rows = []
        for seq, ts, k, sid, payload, h in self.con.execute(q + " ORDER BY seq", args).fetchall():
            rows.append({"seq": seq, "ts_utc": ts, "kind": k, "strategy_id": sid, "hash": h, **json.loads(payload)})
        return pd.DataFrame(rows)
