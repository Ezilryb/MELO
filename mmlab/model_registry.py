"""Registre de modèles : version, paramètres, résultats de validation, date d'entraînement, statut.

Statuts d'une version : `candidate` (entraînée, pas encore décidée) → `champion` (utilisée pour prédire),
puis `archived` (remplacée, ou valide mais non retenue) ; ou `rejected` (a échoué à la validation).
Il y a AU PLUS UN champion par famille de modèles (marché, symbole, horizon) : c'est imposé par un index unique
de la base, pas seulement par le code.

Intégrité : chaque artefact est stocké avec son empreinte SHA-256, vérifiée avant tout chargement.
SÉCURITÉ : les artefacts sont des fichiers `joblib` (pickle). Ne chargez JAMAIS un artefact qui ne provient pas
de votre propre registre : l'empreinte protège contre une altération du fichier, pas contre un registre malveillant.

Le moteur de prédiction ouvre ce registre en LECTURE SEULE (`readonly=True`) : il peut charger le champion, mais
ne peut ni en créer, ni en promouvoir, ni en modifier un. Le journal `events` est en ajout seul.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import joblib

from .registry import canonical_json

STAGES = ("candidate", "champion", "archived", "rejected")

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    version_id TEXT PRIMARY KEY, key TEXT NOT NULL, version_no INTEGER NOT NULL, kind TEXT, stage TEXT NOT NULL,
    created_at TEXT NOT NULL, trained_at TEXT, train_end TEXT, promoted_at TEXT, retired_at TEXT,
    data_hash TEXT, code_version TEXT, artifact_file TEXT NOT NULL, artifact_sha256 TEXT NOT NULL,
    meta_json TEXT NOT NULL, validation_json TEXT, revalidation_json TEXT, parent_version TEXT,
    confirmed INTEGER NOT NULL DEFAULT 1, confirmed_at TEXT, UNIQUE (key, version_no));
CREATE UNIQUE INDEX IF NOT EXISTS one_champion_per_key ON models (key) WHERE stage = 'champion';
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, key TEXT NOT NULL, version_id TEXT,
    event TEXT NOT NULL, detail_json TEXT);
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL, version_id TEXT NOT NULL,
    window_start TEXT NOT NULL, window_end TEXT NOT NULL, ts TEXT NOT NULL, sr_bar REAL, n_obs INTEGER);
"""


class ArtifactIntegrityError(RuntimeError):
    """L'artefact est absent ou son empreinte ne correspond pas à celle enregistrée : il n'est pas chargé."""


class RegistryError(RuntimeError):
    """Opération interdite (registre en lecture seule, transition de statut invalide...)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe(text: str) -> str:
    """Nom de fichier portable (Windows n'accepte pas ':' dans un nom de fichier)."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    def __init__(self, root, readonly: bool = False):
        self.root, self.readonly = Path(root), readonly
        self.db_path = self.root / "registry.sqlite"
        if readonly:
            if not self.db_path.exists():
                raise FileNotFoundError(f"registre de modèles introuvable : {self.db_path}")
            self.con = sqlite3.connect(self.db_path.resolve().as_uri() + "?mode=ro", uri=True)
        else:
            (self.root / "artifacts").mkdir(parents=True, exist_ok=True)
            self.con = sqlite3.connect(str(self.db_path))
            self.con.executescript(SCHEMA)

    # -- cycle de vie de la connexion (indispensable sous Windows pour pouvoir supprimer le dossier) --
    def close(self) -> None:
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _require_write(self) -> None:
        if self.readonly:
            raise RegistryError("registre ouvert en lecture seule")

    # -- écriture -----------------------------------------------------------------------------------
    def register(self, artifact: dict, report: dict) -> str:
        """Enregistre une nouvelle version au statut `candidate` et sauvegarde son artefact. Retourne son identifiant."""
        self._require_write()
        key = report["key"]
        no = int(self.con.execute("SELECT COALESCE(MAX(version_no), 0) FROM models WHERE key=?", (key,)).fetchone()[0]) + 1
        version_id = f"{key}@v{no}"
        rel = Path("artifacts") / _safe(key) / f"v{no}.joblib"
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            joblib.dump(artifact, f, compress=3)
        digest = sha256_file(tmp)
        os.replace(tmp, path)  # écriture atomique : jamais d'artefact à moitié écrit
        with self.con:
            self.con.execute(
                "INSERT INTO models (version_id, key, version_no, kind, stage, created_at, trained_at, train_end, data_hash,"
                " code_version, artifact_file, artifact_sha256, meta_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (version_id, key, no, report.get("kind"), "candidate", _now(), report.get("trained_at"), report.get("cutoff"),
                 report.get("data_hash"), report.get("code_version"), rel.as_posix(), digest, canonical_json(report)),
            )
            self._event(key, version_id, "registered", {"kind": report.get("kind"), "cutoff": report.get("cutoff")})
        return version_id

    def _event(self, key: str, version_id: str | None, event: str, detail: dict | None = None) -> None:
        self.con.execute("INSERT INTO events (ts, key, version_id, event, detail_json) VALUES (?,?,?,?,?)",
                         (_now(), key, version_id, event, canonical_json(detail or {})))

    def log_event(self, key: str, event: str, detail: dict | None = None, version_id: str | None = None) -> None:
        self._require_write()
        with self.con:
            self._event(key, version_id, event, detail)

    def set_validation(self, version_id: str, validation: dict, parent: str | None = None) -> None:
        self._require_write()
        with self.con:
            self.con.execute("UPDATE models SET validation_json=?, parent_version=? WHERE version_id=?",
                             (canonical_json(validation), parent, version_id))

    def set_revalidation(self, version_id: str, report: dict) -> None:
        """Dernière re-validation du champion. La validation qui l'a promu (`validation_json`) n'est JAMAIS écrasée :
        c'est la référence du suivi, qui doit accumuler des preuves sur toute la vie de la version."""
        self._require_write()
        with self.con:
            self.con.execute("UPDATE models SET revalidation_json=? WHERE version_id=?", (canonical_json(report), version_id))

    def record_evaluation(self, key: str, version_id: str, window_start: str, window_end: str, sr_bar: float, n_obs: int) -> None:
        """Compte un « regard » sur une fenêtre de validation : sert au nombre d'essais du Sharpe déflaté."""
        self._require_write()
        with self.con:
            self.con.execute("INSERT INTO evaluations (key, version_id, window_start, window_end, ts, sr_bar, n_obs) VALUES (?,?,?,?,?,?,?)",
                             (key, version_id, window_start, window_end, _now(), sr_bar, n_obs))

    def evaluations(self, key: str, window_start: str, window_end: str) -> list[dict]:
        cur = self.con.execute("SELECT version_id, sr_bar, n_obs FROM evaluations WHERE key=? AND window_start=? AND window_end=?",
                               (key, window_start, window_end))
        return [{"version_id": v, "sr_bar": s, "n_obs": n} for v, s, n in cur.fetchall()]

    def _require_stage(self, version_id: str, expected: str) -> dict:
        row = self.get(version_id)
        if row["stage"] != expected:
            raise RegistryError(f"{version_id} est '{row['stage']}', attendu '{expected}'")
        return row

    def promote(self, version_id: str, reason: str) -> None:
        """candidate → champion. L'ancien champion de la famille est archivé dans la MÊME transaction."""
        self._require_write()
        row = self._require_stage(version_id, "candidate")
        now = _now()
        with self.con:
            old = self.con.execute("SELECT version_id FROM models WHERE key=? AND stage='champion'", (row["key"],)).fetchone()
            if old:
                self.con.execute("UPDATE models SET stage='archived', retired_at=? WHERE version_id=?", (now, old[0]))
                self._event(row["key"], old[0], "archived", {"reason": f"remplacé par {version_id}"})
            self.con.execute("UPDATE models SET stage='champion', promoted_at=?, confirmed=1, confirmed_at=? WHERE version_id=?",
                             (now, now, version_id))
            self._event(row["key"], version_id, "promoted", {"reason": reason, "replaced": old[0] if old else None})

    def reject(self, version_id: str, reason: str) -> None:
        """candidate → rejected (échec de validation). Le champion en place n'est pas touché."""
        self._require_write()
        row = self._require_stage(version_id, "candidate")
        with self.con:
            self.con.execute("UPDATE models SET stage='rejected', retired_at=? WHERE version_id=?", (_now(), version_id))
            self._event(row["key"], version_id, "rejected", {"reason": reason})

    def archive(self, version_id: str, reason: str) -> None:
        """candidate → archived : valide mais non retenue (un meilleur candidat a été promu)."""
        self._require_write()
        row = self._require_stage(version_id, "candidate")
        with self.con:
            self.con.execute("UPDATE models SET stage='archived', retired_at=? WHERE version_id=?", (_now(), version_id))
            self._event(row["key"], version_id, "archived", {"reason": reason})

    def set_confirmation(self, version_id: str, confirmed: bool, detail: dict | None = None) -> None:
        """Le champion a-t-il été re-validé sur les données les plus récentes ? (False : prédictions à signaler)."""
        self._require_write()
        row = self._require_stage(version_id, "champion")
        with self.con:
            self.con.execute("UPDATE models SET confirmed=?, confirmed_at=? WHERE version_id=?", (int(confirmed), _now(), version_id))
            if bool(row["confirmed"]) != bool(confirmed):
                self._event(row["key"], version_id, "confirmed" if confirmed else "unconfirmed", detail or {})

    # -- lecture ------------------------------------------------------------------------------------
    def _to_dict(self, cur, row) -> dict:
        d = dict(zip([c[0] for c in cur.description], row))
        for k in ("meta_json", "validation_json", "revalidation_json"):
            d[k] = json.loads(d[k]) if d[k] else None
        d["confirmed"] = bool(d["confirmed"])
        return d

    def get(self, version_id: str) -> dict:
        cur = self.con.execute("SELECT * FROM models WHERE version_id=?", (version_id,))
        row = cur.fetchone()
        if row is None:
            raise KeyError(version_id)
        return self._to_dict(cur, row)

    def champion(self, key: str) -> dict | None:
        cur = self.con.execute("SELECT * FROM models WHERE key=? AND stage='champion'", (key,))
        row = cur.fetchone()
        return self._to_dict(cur, row) if row else None

    def versions(self, key: str) -> list[dict]:
        ids = [r[0] for r in self.con.execute("SELECT version_id FROM models WHERE key=? ORDER BY version_no", (key,))]
        return [self.get(i) for i in ids]

    def keys(self) -> list[str]:
        return [r[0] for r in self.con.execute("SELECT DISTINCT key FROM models ORDER BY key")]

    def events(self, key: str | None = None) -> list[dict]:
        q, args = "SELECT id, ts, key, version_id, event, detail_json FROM events", ()
        if key is not None:
            q, args = q + " WHERE key=?", (key,)
        return [{"id": i, "ts": ts, "key": k, "version_id": v, "event": e, "detail": json.loads(d) if d else {}}
                for i, ts, k, v, e, d in self.con.execute(q + " ORDER BY id", args).fetchall()]

    def load(self, version_id: str) -> dict:
        """Charge l'artefact APRÈS vérification de son empreinte SHA-256."""
        row = self.get(version_id)
        path = self.root / row["artifact_file"]
        if not path.exists():
            raise ArtifactIntegrityError(f"{version_id} : fichier d'artefact introuvable ({path})")
        if sha256_file(path) != row["artifact_sha256"]:
            raise ArtifactIntegrityError(f"{version_id} : empreinte SHA-256 différente de celle enregistrée — artefact altéré")
        with open(path, "rb") as f:
            return joblib.load(f)

    def verify(self) -> list[str]:
        """Contrôle d'intégrité de TOUS les artefacts. Liste vide = tout est conforme."""
        problems = []
        for (vid,) in self.con.execute("SELECT version_id FROM models ORDER BY key, version_no").fetchall():
            row = self.get(vid)
            path = self.root / row["artifact_file"]
            if not path.exists():
                problems.append(f"{vid} : fichier manquant")
            elif sha256_file(path) != row["artifact_sha256"]:
                problems.append(f"{vid} : empreinte différente")
        return problems
