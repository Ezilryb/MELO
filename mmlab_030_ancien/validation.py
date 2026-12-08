"""Validation temporelle : walk-forward avec purge et embargo, réglage imbriqué, journal des essais, test final verrouillé.

Principes (cahier des charges §4) :

1. Les périodes sont séparées chronologiquement AVANT tout apprentissage de transformation, toute sélection de variables
   ou tout réglage d'hyperparamètre.
2. Dans chaque pli, trois fenêtres consécutives : ENTRAÎNEMENT → CALIBRATION → ÉVALUATION. Le réglage des hyperparamètres
   se fait par validation chronologique INTERNE à l'entraînement (réglage imbriqué).
3. PURGE : une ligne n'entre dans l'entraînement que si l'intervalle de son label est terminé avant la première décision de
   la fenêtre suivante. EMBARGO : marge supplémentaire facultative, utile quand des variables à mémoire longue ou des
   horizons longs rendent la frontière poreuse. Un `gap` fixe n'est acceptable que si le contrat de label le justifie : ici
   la purge est DÉDUITE du contrat (délai + horizon).
4. TEST FINAL VERROUILLÉ : les dernières barres ne servent ni à sélectionner les variables, ni à choisir le modèle, ni à
   régler un seuil. Sa consultation est inscrite dans un journal ; une seconde consultation sous une version du protocole
   modifiée exige une période STRICTEMENT postérieure, jamais consultée.
5. TOUS les essais, y compris abandonnés, sont journalisés : variables, paramètres, fenêtres, graines, métriques, raison du rejet.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .labeling import PredictionContract, known_at, overlapping_pairs


class InsufficientDataError(ValueError):
    """Pas assez d'observations pour un découpage chronologique honnête."""


class ProtocolViolation(RuntimeError):
    """Une règle du protocole a été enfreinte (test final consulté deux fois, protocole non enregistré...)."""


class LockedTestAlreadyOpened(ProtocolViolation):
    pass


class ProtocolReuseError(ProtocolViolation):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Découpage chronologique
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WalkForwardSpec:
    """Paramètres du découpage (tous fixés avant d'observer un résultat)."""

    n_folds: int = 5  # nombre maximal de fenêtres d'évaluation
    eval_len: int = 126  # barres par fenêtre d'évaluation
    cal_len: int = 250  # barres de calibration, immédiatement avant l'évaluation
    min_train: int = 750  # lignes d'entraînement minimales (après purge)
    min_folds: int = 2  # en dessous, aucune évaluation chronologique n'est possible
    embargo: int = 0  # marge supplémentaire (barres) entre la fin des labels d'entraînement et la fenêtre suivante
    train_window: int | None = None  # None : fenêtre extensible ; sinon les `train_window` dernières lignes

    def __post_init__(self):
        if min(self.n_folds, self.eval_len, self.cal_len, self.min_train) < 1 or self.embargo < 0:
            raise ValueError("paramètres de découpage invalides")


@dataclass(frozen=True)
class Fold:
    k: int
    train_rows: np.ndarray  # décisions utilisées pour apprendre (labels connus au plus tard à `cutoff`)
    cal_rows: np.ndarray  # décisions utilisées pour calibrer (labels connus au plus tard à `eval_start`)
    eval_rows: np.ndarray  # décisions évaluées (modèle figé)
    cutoff: int  # position où le modèle est figé (début de la fenêtre de calibration)
    eval_start: int
    eval_end: int  # exclusive

    def summary(self, index: pd.DatetimeIndex | None = None) -> dict:
        def ts(p: int) -> str:
            return pd.Timestamp(index[min(max(p, 0), len(index) - 1)]).date().isoformat() if index is not None else str(p)

        return {"k": self.k, "n_train": int(len(self.train_rows)), "n_cal": int(len(self.cal_rows)), "n_eval": int(len(self.eval_rows)),
                "train": [ts(self.train_rows[0]), ts(self.train_rows[-1])] if len(self.train_rows) else None,
                "cal": [ts(self.cal_rows[0]), ts(self.cal_rows[-1])] if len(self.cal_rows) else None,
                "eval": [ts(self.eval_start), ts(self.eval_end - 1)]}


@dataclass(frozen=True)
class ProtocolSplit:
    """Découpage complet : développement (plis walk-forward) + test final verrouillé."""

    n_bars: int
    t_lock: int  # première décision du test final
    dev_end: int  # fin exclusive des décisions de développement : leurs labels sont ENTIÈREMENT antérieurs au test final
    folds: tuple
    final: Fold  # entraînement + calibration avant le test final ; évaluation = [t_lock, n_bars)
    purged_rows: int = 0  # lignes écartées par la purge (information du rapport)

    def summary(self, index: pd.DatetimeIndex | None = None) -> dict:
        def ts(p: int) -> str:
            return pd.Timestamp(index[min(max(p, 0), len(index) - 1)]).date().isoformat() if index is not None else str(p)

        return {"n_bars": self.n_bars, "dev": [ts(0), ts(self.dev_end - 1)], "final_test": [ts(self.t_lock), ts(self.n_bars - 1)],
                "folds": [f.summary(index) for f in self.folds], "final": self.final.summary(index), "purged_rows": self.purged_rows}


def _rows(valid: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Positions de décision valides dans [lo, hi]."""
    lo, hi = max(int(lo), 0), min(int(hi), len(valid) - 1)
    if hi < lo:
        return np.empty(0, dtype=int)
    idx = np.flatnonzero(valid[lo: hi + 1]) + lo
    return idx


def _fold(k: int, valid: np.ndarray, contract: PredictionContract, a: int, b: int, spec: WalkForwardSpec) -> Fold:
    """Fenêtre d'évaluation [a, b) précédée de sa calibration et de son entraînement, purgés par le contrat."""
    p, emb = contract.purge, spec.embargo
    c = a - spec.cal_len  # le modèle est figé ici
    train = _rows(valid, 0, c - p - emb)  # labels connus à c (moins l'embargo)
    if spec.train_window is not None:
        train = train[-spec.train_window:]
    cal = _rows(valid, c, a - p - emb)  # labels connus à a (moins l'embargo)
    ev = _rows(valid, a, b - 1)
    # les lignes dont le label dépasse la frontière sont écartées : on ne les compte que pour l'information du rapport
    return Fold(k, train, cal, ev, int(c), int(a), int(b))


def make_split(valid, contract: PredictionContract, spec: WalkForwardSpec | None = None, final_test_bars: int = 500) -> ProtocolSplit:
    """Construit le découpage chronologique. `valid[i]` = la décision i a des variables exploitables.

    Les décisions de développement sont celles dont le label est entièrement connu AVANT le test final ; les dernières
    (`purge`) décisions avant le test final sont donc inutilisées : leur label contiendrait des prix du test final.
    """
    spec = spec or WalkForwardSpec()
    valid = np.asarray(valid, dtype=bool)
    n, p = len(valid), contract.purge
    if final_test_bars < 1 or final_test_bars >= n:
        raise InsufficientDataError("test final incompatible avec la longueur des données")
    t_lock = n - final_test_bars
    dev_end = t_lock - p  # exclusive : décisions i < dev_end ont leur label (fin i + p <= t_lock - 1... ) dans le développement
    folds = []
    # fenêtres de la plus récente à la plus ancienne ; on s'arrête quand l'entraînement minimal n'est plus atteint
    for j in range(spec.n_folds):
        b = dev_end - j * spec.eval_len
        a = b - spec.eval_len
        if a - spec.cal_len - p - spec.embargo <= 0:
            break
        f = _fold(0, valid, contract, a, b, spec)
        if len(f.train_rows) < spec.min_train or len(f.cal_rows) < 30 or len(f.eval_rows) < 20:
            break
        folds.append(f)
    folds = folds[::-1]
    if len(folds) < spec.min_folds:
        raise InsufficientDataError(f"{len(folds)} pli(s) chronologique(s) possible(s) < minimum {spec.min_folds} "
                                    f"(données : {n} barres, test final : {final_test_bars}, entraînement minimal : {spec.min_train})")
    folds = [Fold(i + 1, f.train_rows, f.cal_rows, f.eval_rows, f.cutoff, f.eval_start, f.eval_end) for i, f in enumerate(folds)]
    fin = _fold(0, valid, contract, t_lock, n, spec)
    if len(fin.train_rows) < spec.min_train or len(fin.cal_rows) < 30:
        raise InsufficientDataError("entraînement ou calibration insuffisant avant le test final")
    split = ProtocolSplit(n, t_lock, dev_end, tuple(folds), fin)
    for f in (*split.folds, split.final):
        check_fold_integrity(f, contract, spec.embargo)
    return split


def check_fold_integrity(fold: Fold, contract: PredictionContract, embargo: int = 0) -> None:
    """Lève `ProtocolViolation` si un pli enfreint l'ordre chronologique ou laisse un label chevaucher la frontière suivante."""
    tr, ca, ev = fold.train_rows, fold.cal_rows, fold.eval_rows
    if len(tr) and len(ca) and not tr.max() < ca.min():
        raise ProtocolViolation("entraînement non antérieur à la calibration")
    if len(ca) and len(ev) and not ca.max() < ev.min():
        raise ProtocolViolation("calibration non antérieure à l'évaluation")
    if len(tr) and known_at(contract, tr).max() > fold.cutoff - embargo:
        raise ProtocolViolation("un label d'entraînement n'est pas connu à la date de figement du modèle (purge insuffisante)")
    if len(ca) and known_at(contract, ca).max() > fold.eval_start - embargo:
        raise ProtocolViolation("un label de calibration n'est pas connu au début de l'évaluation (purge insuffisante)")
    if overlapping_pairs(tr, ev, contract) or overlapping_pairs(ca, ev, contract) or overlapping_pairs(tr, ca, contract):
        raise ProtocolViolation("intervalles de labels chevauchants entre entraînement/calibration et évaluation")


# ---------------------------------------------------------------------------
# Réglage imbriqué
# ---------------------------------------------------------------------------
def inner_splits(rows: np.ndarray, contract: PredictionContract, n_splits: int = 3, min_train: int = 250) -> list[tuple[np.ndarray, np.ndarray]]:
    """Validation chronologique INTERNE à l'entraînement (jamais la fenêtre de calibration ni d'évaluation).

    Les `n_splits` derniers blocs servent tour à tour de validation ; l'entraînement interne est purgé du chevauchement
    des labels. Si les lignes sont trop peu nombreuses, retourne moins de découpages (éventuellement aucun).
    """
    rows = np.sort(np.asarray(rows))
    n = len(rows)
    if n < min_train + n_splits * 40:
        return []
    blk = (n - min_train) // n_splits
    out = []
    for j in range(n_splits):
        v0 = min_train + j * blk
        v1 = n if j == n_splits - 1 else v0 + blk
        va = rows[v0:v1]
        tr = rows[:v0]
        tr = tr[known_at(contract, tr) <= va[0]]  # purge : labels d'entraînement connus avant la première validation
        if len(tr) >= min_train // 2 and len(va) >= 20:
            out.append((tr, va))
    return out


def nested_tune(fit_predict, grid: list[dict], X: np.ndarray, y: np.ndarray, rows: np.ndarray, contract: PredictionContract,
                loss, n_splits: int = 3) -> tuple[dict, list[dict]]:
    """Choisit les hyperparamètres par validation chronologique interne.

    `fit_predict(params, X_tr, y_tr, X_va) -> proba` ; `loss(y_va, proba) -> float` (plus bas = meilleur).
    `X`, `y` sont indexés par POSITION de barre (même longueur que les données) ; `rows` = positions d'entraînement.
    Retourne (meilleurs paramètres, tableau complet des essais). Un seul point de grille ou aucun découpage possible :
    paramètres par défaut = premier élément, sans réglage.
    """
    table: list[dict] = []
    splits = inner_splits(rows, contract, n_splits)
    if len(grid) == 1 or not splits:
        return dict(grid[0]), [{"params": dict(g), "cv_loss": None, "n_splits": 0} for g in grid]
    for params in grid:
        losses = []
        for tr, va in splits:
            if len(np.unique(y[tr])) < 2:
                continue
            losses.append(float(loss(y[va], fit_predict(params, X[tr], y[tr], X[va]))))
        table.append({"params": dict(params), "cv_loss": float(np.mean(losses)) if losses else None, "n_splits": len(losses)})
    ok = [t for t in table if t["cv_loss"] is not None]
    if not ok:
        return dict(grid[0]), table
    return dict(min(ok, key=lambda t: t["cv_loss"])["params"]), table


# ---------------------------------------------------------------------------
# Journal des essais et test final verrouillé
# ---------------------------------------------------------------------------
_SCHEMA = """
CREATE TABLE IF NOT EXISTS protocols (protocol_hash TEXT PRIMARY KEY, ts TEXT NOT NULL, contract_hash TEXT NOT NULL, definition TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS trials (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, study TEXT NOT NULL, instrument TEXT NOT NULL, protocol_hash TEXT NOT NULL,
    stage TEXT NOT NULL, name TEXT NOT NULL, config TEXT, windows TEXT, seed INTEGER, metrics TEXT, status TEXT NOT NULL, reason TEXT);
CREATE TABLE IF NOT EXISTS openings (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, instrument TEXT NOT NULL, contract_hash TEXT NOT NULL, protocol_hash TEXT NOT NULL,
    f_start TEXT NOT NULL, f_end TEXT NOT NULL, purpose TEXT, n_overlap INTEGER NOT NULL DEFAULT 0);
"""
STAGES = ("inner_cv", "outer_wf", "candidate", "final_test")  # `candidate` : un essai de stratégie compté pour le Sharpe déflaté


def protocol_hash(contract: PredictionContract, policy: dict, code_protocol_version: str) -> str:
    """Empreinte de la version du protocole : contrat + seuils + version du code de protocole."""
    payload = json.dumps({"contract": contract.as_dict(), "policy": policy, "code": code_protocol_version}, sort_keys=True,
                         default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class TrialLedger:
    """Journal en ajout seul des essais, des protocoles pré-enregistrés et des consultations du test final."""

    def __init__(self, path=":memory:"):
        self.con = sqlite3.connect(str(path))
        self.con.executescript(_SCHEMA)

    def close(self) -> None:
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- protocoles --------------------------------------------------------------------------------
    def register_protocol(self, phash: str, contract_hash: str, definition: dict) -> None:
        """Pré-enregistre le protocole AVANT toute consultation du test final (idempotent)."""
        with self.con:
            self.con.execute("INSERT OR IGNORE INTO protocols VALUES (?,?,?,?)", (phash, _now(), contract_hash, json.dumps(definition, default=str, sort_keys=True)))

    def protocol_registered(self, phash: str) -> bool:
        return self.con.execute("SELECT 1 FROM protocols WHERE protocol_hash=?", (phash,)).fetchone() is not None

    # -- essais ------------------------------------------------------------------------------------
    def record_trial(self, study: str, instrument: str, phash: str, stage: str, name: str, config: dict | None = None,
                     windows: dict | None = None, seed: int | None = None, metrics: dict | None = None,
                     status: str = "kept", reason: str = "") -> int:
        if stage not in STAGES:
            raise ValueError(f"stage doit valoir l'un de {STAGES}")
        if status not in ("kept", "rejected", "abandoned"):
            raise ValueError("status doit valoir kept, rejected ou abandoned")
        with self.con:
            cur = self.con.execute(
                "INSERT INTO trials (ts, study, instrument, protocol_hash, stage, name, config, windows, seed, metrics, status, reason)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (_now(), study, instrument, phash, stage, name, json.dumps(config or {}, default=str, sort_keys=True),
                 json.dumps(windows or {}, default=str), seed, json.dumps(metrics or {}, default=_json_default), status, reason))
        return int(cur.lastrowid)

    def trials(self, study: str | None = None, stage: str | None = None) -> list[dict]:
        q, args, cl = "SELECT id, ts, study, instrument, protocol_hash, stage, name, config, windows, seed, metrics, status, reason FROM trials", [], []
        if study is not None:
            cl.append("study=?"); args.append(study)
        if stage is not None:
            cl.append("stage=?"); args.append(stage)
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

    # -- test final ---------------------------------------------------------------------------------
    def openings(self, instrument: str) -> list[dict]:
        keys = ("id", "ts", "instrument", "contract_hash", "protocol_hash", "f_start", "f_end", "purpose", "n_overlap")
        rows = self.con.execute("SELECT id, ts, instrument, contract_hash, protocol_hash, f_start, f_end, purpose, n_overlap FROM openings"
                                " WHERE instrument=? ORDER BY id", (instrument,)).fetchall()
        return [dict(zip(keys, r)) for r in rows]


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


@dataclass
class LockedTest:
    """Fenêtre finale verrouillée. `open()` est le SEUL moyen de la consulter ; chaque ouverture est inscrite dans le journal.

    Règles :
      * le protocole doit être pré-enregistré (donc défini AVANT de voir le résultat) ;
      * même protocole, même fenêtre : une seule consultation (sauf `reproduction=True`, signalée) ;
      * contrat identique mais protocole MODIFIÉ depuis une consultation : la nouvelle fenêtre doit commencer strictement
        après la fin de toute fenêtre déjà consultée (nouvel avenir non consulté) ;
      * toute consultation d'une fenêtre qui chevauche des consultations antérieures sur le même instrument augmente
        `n_overlap` : la correction des tests répétés (α / (1 + n_overlap)) en tient compte.
    """

    ledger: TrialLedger
    instrument: str
    contract_hash: str
    protocol_hash: str
    f_start: str
    f_end: str

    def open(self, purpose: str = "décision", reproduction: bool = False) -> dict:
        led = self.ledger
        if not led.protocol_registered(self.protocol_hash):
            raise ProtocolViolation("protocole non pré-enregistré : il doit l'être avant toute consultation du test final")
        prev = led.openings(self.instrument)
        s, e = pd.Timestamp(self.f_start), pd.Timestamp(self.f_end)
        same = [o for o in prev if o["protocol_hash"] == self.protocol_hash and o["f_start"] == self.f_start and o["f_end"] == self.f_end]
        if same and not reproduction:
            raise LockedTestAlreadyOpened(f"test final {self.f_start[:10]} → {self.f_end[:10]} déjà consulté sous ce protocole ; "
                                          "une nouvelle consultation exige un nouveau protocole ET une période postérieure non consultée")
        changed = [o for o in prev if o["contract_hash"] == self.contract_hash and o["protocol_hash"] != self.protocol_hash]
        if changed and not reproduction:
            last_end = max(pd.Timestamp(o["f_end"]) for o in changed)
            if s <= last_end:
                raise ProtocolReuseError(f"protocole modifié depuis la consultation du {last_end.date()} : le nouveau test final doit "
                                         f"commencer après cette date (début demandé : {s.date()})")
        n_overlap = sum(1 for o in prev if pd.Timestamp(o["f_start"]) <= e and pd.Timestamp(o["f_end"]) >= s)
        if reproduction:
            return {"n_overlap": n_overlap, "reproduction": True}
        with led.con:
            led.con.execute("INSERT INTO openings (ts, instrument, contract_hash, protocol_hash, f_start, f_end, purpose, n_overlap) VALUES (?,?,?,?,?,?,?,?)",
                            (_now(), self.instrument, self.contract_hash, self.protocol_hash, self.f_start, self.f_end, purpose, n_overlap))
        return {"n_overlap": n_overlap, "reproduction": False}


def alpha_effective(alpha: float, n_overlap: int) -> float:
    """Niveau corrigé des tests répétés sur des fenêtres qui se chevauchent (Bonferroni : prudent, simple, documenté)."""
    return float(alpha) / (1 + max(int(n_overlap), 0))


# ---------------------------------------------------------------------------
# Sonde de causalité (anti-fuite)
# ---------------------------------------------------------------------------
def causality_probe(score_fn, bars: pd.DataFrame, n_cuts: int = 6, min_len: int = 300, seed: int = 0, atol: float = 1e-9) -> list[str]:
    """Retourne les colonnes dont la valeur à la barre k CHANGE quand on retire le futur (barres > k).

    `score_fn(bars) -> DataFrame` indexée comme `bars`. Un calcul causal donne, à la dernière barre d'une série tronquée en k,
    exactement la valeur qu'il donne à la barre k de la série complète. Toute normalisation globale, tout décalage vers l'avenir,
    toute statistique estimée sur toute la période, ou toute barre non terminée utilisée font échouer cette sonde.
    Liste vide : aucune fuite détectée PAR CE TEST (il ne prouve pas l'absence de toute fuite).
    """
    full = score_fn(bars)
    rng = np.random.default_rng(seed)
    cuts = sorted(rng.choice(np.arange(min_len, len(bars) - 1), size=min(n_cuts, max(len(bars) - min_len - 1, 1)), replace=False))
    bad: set[str] = set()
    for k in cuts:
        part = score_fn(bars.iloc[: k + 1]).iloc[-1]
        ref = full.iloc[k]
        for c in full.columns:
            a, b = part[c], ref[c]
            if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
                if not (np.isnan(a) and np.isnan(b)) and not np.isclose(a, b, atol=atol, rtol=1e-7):
                    bad.add(str(c))
            elif a != b:
                bad.add(str(c))
    return sorted(bad)
