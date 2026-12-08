"""Pipeline de données : récupération INCRÉMENTALE de nouvelles données, détection des révisions, barres terminées seulement.

Le magasin conserve les données BRUTES telles que le connecteur les fournit (avant normalisation propre au marché),
dans un fichier CSV par (marché, symbole). À chaque mise à jour :

  * seules les barres nouvelles sont ajoutées ; une zone de recouvrement est re-téléchargée et comparée à ce qui est
    stocké : si le fournisseur a corrigé le passé, c'est signalé (`flag`, par défaut : les données stockées sont conservées,
    pour que les modèles déjà entraînés restent reproductibles), accepté (`accept`) ou refusé (`raise`) ;
  * les barres non terminées sont écartées : utiliser une clôture provisoire comme si elle était définitive est l'une
    des erreurs de production les plus courantes (hypothèse : barres quotidiennes) ;
  * chaque mise à jour laisse une ligne dans `vintages.jsonl` (heure, nombre de lignes, révisions, empreinte).

La préparation (normalisation du marché, nettoyage, contrôle qualité) est celle de `data.load_dataset`, inchangée.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DataConnector, Dataset, _slice, data_fingerprint, load_dataset
from .markets import MarketSpec


class DataRevisionError(RuntimeError):
    """Le fournisseur a modifié des barres déjà stockées (politique `raise`)."""


@dataclass
class UpdateReport:
    market: str
    symbol: str
    n_fetched: int
    n_new: int
    n_revised: int
    revised_dates: list = field(default_factory=list)
    n_incomplete_dropped: int = 0
    n_total: int = 0
    last_date: str | None = None
    raw_hash: str = ""
    revision_policy: str = "flag"
    first_load: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def _utc_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.index = pd.DatetimeIndex(out.index)
    out.index = out.index.tz_localize("UTC") if out.index.tz is None else out.index.tz_convert("UTC")
    return out.sort_index(kind="stable")


def _keyed(df: pd.DataFrame) -> pd.DataFrame:
    """Clé stable par ligne (date, et contrat pour les futures) pour comparer deux versions des mêmes données."""
    key = df.index.strftime("%Y-%m-%dT%H:%M:%S")
    if "contract" in df.columns:
        key = key + "|" + df["contract"].astype(str).to_numpy()
    out = df.copy()
    out.index = pd.Index(key)
    return out


def _revisions(old: pd.DataFrame, new: pd.DataFrame, rtol: float = 1e-9) -> tuple[int, list]:
    """Lignes de la zone de recouvrement qui diffèrent, ont disparu ou sont apparues avec rétroactivité."""
    a, b = _keyed(old), _keyed(new)
    bad = set(a.index.symmetric_difference(b.index))
    common = a.index.intersection(b.index)
    for col in (c for c in a.columns if c in b.columns):
        x, y = a.loc[common, col], b.loc[common, col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            diff = ~np.isclose(x.to_numpy(float), y.to_numpy(float), rtol=rtol, atol=1e-12, equal_nan=True)
        else:
            diff = (x.astype(str) != y.astype(str)).to_numpy()
        bad |= set(common[diff])
    dates = sorted({k.split("|")[0][:10] for k in bad})
    return len(bad), dates


class DataStore:
    """Magasin local de données brutes : un CSV par (marché, symbole) + un journal des mises à jour."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._cache: dict[Path, tuple[tuple, pd.DataFrame]] = {}  # lecture évitée tant que le fichier n'a pas changé

    @staticmethod
    def _signature(p: Path) -> tuple:
        st = p.stat()
        return (st.st_mtime_ns, st.st_size)

    def path(self, market: str, symbol: str) -> Path:
        return self.root / f"{_safe(market)}__{_safe(symbol)}.csv"

    def read_raw(self, market: str, symbol: str) -> pd.DataFrame | None:
        p = self.path(market, symbol)
        if not p.exists():
            return None
        sig = self._signature(p)
        hit = self._cache.get(p)
        if hit is not None and hit[0] == sig:
            return hit[1].copy()
        df = pd.read_csv(p, encoding="utf-8")
        df.index = pd.to_datetime(df.pop("date"), utc=True)
        df.index.name = None
        if "expiry" in df.columns:
            df["expiry"] = pd.to_datetime(df["expiry"], utc=True)
        self._cache[p] = (sig, df)
        return df.copy()

    def _write(self, market: str, symbol: str, df: pd.DataFrame, append_rows: pd.DataFrame | None = None) -> None:
        """Réécrit le fichier (atomiquement) ou, si seules des lignes nouvelles sont ajoutées, les ajoute à la suite."""
        p = self.path(market, symbol)
        if append_rows is not None and p.exists() and list(append_rows.columns) == list(df.columns):
            with open(p, "a", encoding="utf-8", newline="") as f:
                f.write(append_rows.to_csv(header=False, index_label="date", lineterminator="\n"))
                f.flush()
                os.fsync(f.fileno())
        else:
            tmp = p.with_name(p.name + ".tmp")
            df.to_csv(tmp, index_label="date", encoding="utf-8", lineterminator="\n")
            os.replace(tmp, p)  # écriture atomique
        self._cache[p] = (self._signature(p), df)

    def update(self, connector: DataConnector, market: MarketSpec, symbol: str, now=None, overlap_bars: int = 10,
               bar_length: pd.Timedelta = pd.Timedelta(days=1), on_revision: str = "flag", rtol: float = 1e-9) -> UpdateReport:
        """Récupère les barres nouvelles (et re-télécharge un recouvrement pour détecter les révisions)."""
        if on_revision not in ("flag", "accept", "raise"):
            raise ValueError("on_revision doit valoir 'flag', 'accept' ou 'raise'")
        stored = self.read_raw(market.name, symbol)
        first = stored is None or len(stored) == 0
        start = None if first else stored.index.max() - overlap_bars * bar_length
        fetched = _utc_index(connector.fetch(symbol, start=start))
        now_ts = pd.Timestamp.now(tz="UTC") if now is None else (pd.Timestamp(now).tz_localize("UTC") if pd.Timestamp(now).tzinfo is None else pd.Timestamp(now).tz_convert("UTC"))
        complete = (fetched.index + bar_length) <= now_ts
        n_incomplete = int((~complete).sum())
        fetched = fetched[complete]

        n_rev, rev_dates = 0, []
        appendable = False
        if first:
            combined, new_rows = fetched, fetched
        else:
            last = stored.index.max()
            overlap_new = fetched[fetched.index <= last]
            new_rows = fetched[fetched.index > last]
            if len(overlap_new):
                lo = overlap_new.index.min()
                n_rev, rev_dates = _revisions(stored[stored.index >= lo], overlap_new, rtol)
            if n_rev and on_revision == "raise":
                raise DataRevisionError(f"{symbol} : {n_rev} ligne(s) déjà stockée(s) ont été modifiées par le fournisseur ({rev_dates[:3]}...)")
            base = stored
            if n_rev and on_revision == "accept":
                base = stored[stored.index < overlap_new.index.min()]
                new_rows = fetched
            combined = pd.concat([base, new_rows]).sort_index(kind="stable")
            appendable = base is stored and len(new_rows) > 0 and set(new_rows.columns) <= set(stored.columns)
            if appendable:  # même colonnes que le fichier : on n'ajoute que les lignes nouvelles
                combined = combined.reindex(columns=stored.columns)
                new_rows = new_rows.reindex(columns=stored.columns)
        if len(combined) and (first or n_rev or len(new_rows) > 0):
            self._write(market.name, symbol, combined, new_rows if appendable else None)
        report = UpdateReport(
            market.name, symbol, int(len(fetched)), int(len(new_rows)), int(n_rev), rev_dates[:10], n_incomplete, int(len(combined)),
            pd.Timestamp(combined.index.max()).isoformat() if len(combined) else None,
            data_fingerprint(combined) if len(combined) else "", on_revision, first)
        with open(self.root / "vintages.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **report.to_dict()}, ensure_ascii=False) + "\n")
        return report

    def vintages(self) -> list[dict]:
        p = self.root / "vintages.jsonl"
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()] if p.exists() else []

    def connector(self, market_name: str) -> "StoreConnector":
        return StoreConnector(self, market_name)

    def dataset(self, market: MarketSpec, symbol: str, end=None, strict: bool = True) -> Dataset:
        """Données préparées (normalisation du marché, nettoyage, contrôle qualité) jusqu'à `end` incluse."""
        return load_dataset(self.connector(market.name), market, symbol, end=end, strict=strict)


class StoreConnector(DataConnector):
    """Expose le magasin comme n'importe quelle source : `load_dataset` s'applique donc sans modification."""

    def __init__(self, store: DataStore, market_name: str):
        self.store, self.market_name = store, market_name

    def fetch(self, symbol, start=None, end=None):
        raw = self.store.read_raw(self.market_name, symbol)
        if raw is None:
            raise FileNotFoundError(f"aucune donnée stockée pour {self.market_name}:{symbol} : lancer d'abord une mise à jour")
        return _slice(raw, start, end)
