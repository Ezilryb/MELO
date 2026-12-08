"""Importation traçable : fichier brut → copie sous son empreinte → manifeste → jeu de données reproductible."""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
from datetime import datetime, timezone

import pandas as pd

from .. import __version__
from ..data import DataConnector, Dataset, load_dataset
from ..markets import MarketSpec, get_market
from ..registry import to_jsonable
from .formats import PARSER_VERSION, parse_file

MANIFEST_SCHEMA = 1


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class RawFrameConnector(DataConnector):
    """Connecteur en mémoire : sert des données brutes déjà analysées."""

    def __init__(self, frames: dict):
        self.frames = frames

    def fetch(self, symbol, start=None, end=None):
        df = self.frames[symbol]
        if start is not None:
            df = df[df.index >= pd.Timestamp(start, tz="UTC")]
        if end is not None:
            df = df[df.index <= pd.Timestamp(end, tz="UTC")]
        return df


def _market(market) -> MarketSpec:
    return market if isinstance(market, MarketSpec) else get_market(market)


def ingest(path, symbol: str, market, fmt: str, source: str, license_note: str, store_dir, collected_at: str | None = None, adjustment_note: str = "",
           options: dict | None = None, strict: bool = False, synthetic: bool = False) -> dict:
    """Importe UN fichier brut. Retourne {"manifest": ..., "dataset": Dataset, "manifest_path": ...}.

    `source` : d'où vient le fichier (fournisseur, URL ou procédure d'export) ; `license_note` : conditions d'utilisation à
    respecter (le logiciel ne les vérifie pas) ; `collected_at` : date de collecte (UTC, ISO) — par défaut, maintenant.
    Le fichier brut est copié, jamais modifié, sous `<store>/raw/<symbole>/<sha256 court>_<nom>`.
    `synthetic=True` marque le fichier comme FABRIQUÉ (tests, démonstrations) : l'audit le signale et il ne prouve rien sur les marchés.
    `strict=True` lève une erreur si le contrôle qualité trouve une anomalie bloquante ; sinon l'anomalie est consignée dans le manifeste.
    """
    options = dict(options or {})
    mk = _market(market)
    src = pathlib.Path(path)
    store = pathlib.Path(store_dir)
    digest = sha256_file(src)
    raw_dir = store / "raw" / symbol
    raw_dir.mkdir(parents=True, exist_ok=True)
    stored = raw_dir / f"{digest[:16]}_{src.name}"
    if not stored.exists():
        shutil.copy2(src, stored)
    raw, notes = parse_file(stored, fmt, **options)
    ds = load_dataset(RawFrameConnector({symbol: raw}), mk, symbol, strict=strict)
    manifest = {
        "schema": MANIFEST_SCHEMA, "symbol": symbol, "market": mk.name, "format": fmt, "options": options,
        "synthetic": bool(synthetic), "source": source, "license_note": license_note, "collected_at_utc": collected_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ingested_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw": {"original_name": src.name, "stored_path": str(stored.relative_to(store)), "sha256": digest, "bytes": stored.stat().st_size, "n_rows": int(len(raw)),
                "first": str(raw.index[0]) if len(raw) else None, "last": str(raw.index[-1]) if len(raw) else None},
        "parser": {"version": PARSER_VERSION, "notes": notes}, "adjustment_note": adjustment_note,
        "cleaning": to_jsonable(ds.cleaning), "quality": ds.quality.to_dict(),
        "dataset": {"data_hash": ds.data_hash, "n_rows": int(len(ds.bars)), "start": str(ds.bars.index[0]), "end": str(ds.bars.index[-1])},
        "package_version": __version__,
        "reproduce": f"python -m mmlab data-verify --store {store} --symbol {symbol}",
    }
    mdir = store / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    mpath = mdir / f"{symbol}.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return {"manifest": manifest, "dataset": ds, "manifest_path": mpath}


def _load_manifest(manifest, store_dir) -> tuple[dict, pathlib.Path]:
    store = pathlib.Path(store_dir)
    if isinstance(manifest, dict):
        return manifest, store
    m = json.loads(pathlib.Path(manifest).read_text(encoding="utf-8"))
    return m, store


def rebuild_dataset(manifest, store_dir) -> Dataset:
    """Reconstruit le jeu de données À PARTIR DU FICHIER BRUT conservé et de son manifeste (aucune autre information)."""
    m, store = _load_manifest(manifest, store_dir)
    stored = store / m["raw"]["stored_path"]
    raw, _ = parse_file(stored, m["format"], **m["options"])
    ds = load_dataset(RawFrameConnector({m["symbol"]: raw}), get_market(m["market"]), m["symbol"], strict=False)
    ds.store_dir = store  # le modèle commun retrouve ainsi, dans le même dépôt, les autres marchés de la classe d'actifs
    return ds


def verify_manifest(manifest, store_dir) -> dict:
    """Vérifie : fichier brut présent et inchangé (SHA-256), jeu de données reconstruit identique (empreinte)."""
    m, store = _load_manifest(manifest, store_dir)
    stored = store / m["raw"]["stored_path"]
    out = {"symbol": m["symbol"], "raw_file_exists": stored.exists(), "raw_sha256_ok": False, "dataset_hash_reproduced": False, "differences": []}
    if not stored.exists():
        out["differences"].append("fichier brut introuvable")
        return out
    out["raw_sha256_ok"] = sha256_file(stored) == m["raw"]["sha256"]
    if not out["raw_sha256_ok"]:
        out["differences"].append("le fichier brut a été modifié depuis l'importation (empreinte SHA-256 différente)")
    ds = rebuild_dataset(m, store)
    out["dataset_hash_reproduced"] = ds.data_hash == m["dataset"]["data_hash"]
    if not out["dataset_hash_reproduced"]:
        out["differences"].append("le jeu de données reconstruit diffère de celui du manifeste (empreinte différente : version des bibliothèques, du nettoyage ou fichier modifié)")
    out["package_version_manifest"], out["package_version_now"] = m.get("package_version"), __version__
    out["ok"] = bool(out["raw_sha256_ok"] and out["dataset_hash_reproduced"])
    return out
