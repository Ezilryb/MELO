"""Historique des chats, messages et séances d'entraînement (SQLite local, un fichier)."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .. import paths

MODES = ("offline", "speed", "training")
SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, mode TEXT NOT NULL, profile_id TEXT, profile_name TEXT, market TEXT,
  symbol TEXT, status TEXT DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT NOT NULL, role TEXT NOT NULL, kind TEXT NOT NULL, content TEXT NOT NULL, ts TEXT NOT NULL,
  FOREIGN KEY(chat_id) REFERENCES chats(id) ON DELETE CASCADE);
CREATE INDEX IF NOT EXISTS ix_messages_chat ON messages(chat_id);
CREATE TABLE IF NOT EXISTS training_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, profile_id TEXT NOT NULL, symbol TEXT NOT NULL, started_at TEXT NOT NULL, seconds REAL NOT NULL,
  n_bars INTEGER NOT NULL, status TEXT, decision TEXT, version_id TEXT, report_dir TEXT, stats TEXT);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ChatStore:
    def __init__(self, path: Path | None = None):
        self.path = path or (paths.app_dir() / "history.sqlite")
        with self._con() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def _con(self):
        con = sqlite3.connect(str(self.path), timeout=10)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        try:
            with con:
                yield con
        finally:
            con.close()

    # -- chats --------------------------------------------------------------------------------------------------------
    def create_chat(self, mode: str, profile_id: str, profile_name: str, market: str, title: str = "Nouveau chat") -> str:
        if mode not in MODES:
            raise ValueError(mode)
        cid, ts = uuid.uuid4().hex[:12], now_iso()
        with self._con() as con:
            con.execute("INSERT INTO chats (id,title,mode,profile_id,profile_name,market,symbol,status,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (cid, title, mode, profile_id, profile_name, market, "", "", ts, ts))
        return cid

    def update_chat(self, cid: str, **fields) -> None:
        allowed = {"title", "mode", "profile_id", "profile_name", "market", "symbol", "status"}
        sets = {k: v for k, v in fields.items() if k in allowed}
        if not sets:
            return
        with self._con() as con:
            con.execute(f"UPDATE chats SET {', '.join(k + '=?' for k in sets)}, updated_at=? WHERE id=?", (*sets.values(), now_iso(), cid))

    def get_chat(self, cid: str) -> dict | None:
        with self._con() as con:
            r = con.execute("SELECT * FROM chats WHERE id=?", (cid,)).fetchone()
            if not r:
                return None
            d = dict(r)
            d["n_messages"] = con.execute("SELECT COUNT(*) FROM messages WHERE chat_id=?", (cid,)).fetchone()[0]
            return d

    def list_chats(self) -> list[dict]:
        with self._con() as con:
            rows = con.execute("SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.chat_id=c.id) AS n_messages FROM chats c ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    def delete_chats(self, ids: list[str]) -> int:
        with self._con() as con:
            n = 0
            for cid in ids:
                n += con.execute("DELETE FROM chats WHERE id=?", (cid,)).rowcount
        return n

    # -- messages -----------------------------------------------------------------------------------------------------
    def add_message(self, cid: str, role: str, kind: str, content: dict | str) -> int:
        payload = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)
        with self._con() as con:
            cur = con.execute("INSERT INTO messages (chat_id,role,kind,content,ts) VALUES (?,?,?,?,?)", (cid, role, kind, payload, now_iso()))
            con.execute("UPDATE chats SET updated_at=? WHERE id=?", (now_iso(), cid))
            return int(cur.lastrowid)

    def messages(self, cid: str) -> list[dict]:
        with self._con() as con:
            rows = con.execute("SELECT * FROM messages WHERE chat_id=? ORDER BY id", (cid,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["content"] = json.loads(d["content"])
            except ValueError:
                pass
            out.append(d)
        return out

    # -- gestion du stockage ------------------------------------------------------------------------------------------
    def days(self) -> list[dict]:
        """Une ligne par jour (heure locale) : nombre de chats, de messages et taille approximative en octets."""
        out: dict[str, dict] = {}
        with self._con() as con:
            rows = con.execute("SELECT c.id, c.created_at, COALESCE((SELECT SUM(LENGTH(content)) FROM messages WHERE chat_id=c.id),0) AS size,"
                               " (SELECT COUNT(*) FROM messages WHERE chat_id=c.id) AS n FROM chats c ORDER BY created_at DESC").fetchall()
        for r in rows:
            day = datetime.fromisoformat(r["created_at"]).astimezone().date().isoformat()
            d = out.setdefault(day, {"day": day, "chats": 0, "messages": 0, "bytes": 0, "ids": []})
            d["chats"] += 1
            d["messages"] += r["n"]
            d["bytes"] += r["size"]
            d["ids"].append(r["id"])
        return sorted(out.values(), key=lambda x: x["day"], reverse=True)

    def file_size(self) -> int:
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    def vacuum(self) -> None:
        con = sqlite3.connect(str(self.path))
        try:
            con.execute("VACUUM")
        finally:
            con.close()

    # -- séances d'entraînement ---------------------------------------------------------------------------------------
    def add_training_run(self, profile_id: str, symbol: str, started_at: str, seconds: float, n_bars: int, status: str, decision: str,
                         version_id: str | None, report_dir: str, stats: dict) -> int:
        with self._con() as con:
            cur = con.execute("INSERT INTO training_runs (profile_id,symbol,started_at,seconds,n_bars,status,decision,version_id,report_dir,stats) VALUES (?,?,?,?,?,?,?,?,?,?)",
                              (profile_id, symbol, started_at, float(seconds), int(n_bars), status, decision, version_id, report_dir, json.dumps(stats, default=str)))
            return int(cur.lastrowid)

    def training_runs(self, profile_id: str, symbol: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM training_runs WHERE profile_id=?", [profile_id]
        if symbol:
            q += " AND symbol=?"
            args.append(symbol)
        with self._con() as con:
            rows = con.execute(q + " ORDER BY id DESC", args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["stats"] = json.loads(d["stats"] or "{}")
            out.append(d)
        return out

    def training_totals(self, profile_id: str) -> dict:
        """Totaux d'un modèle : barres (chandelles) vues à l'entraînement et heures de calcul cumulées."""
        with self._con() as con:
            r = con.execute("SELECT COUNT(*) n, COALESCE(SUM(n_bars),0) bars, COALESCE(SUM(seconds),0) sec FROM training_runs WHERE profile_id=?", (profile_id,)).fetchone()
        return {"runs": r["n"], "candles": int(r["bars"]), "hours": float(r["sec"]) / 3600.0}
