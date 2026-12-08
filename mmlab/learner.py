"""Le modèle commun : UN apprenant, entraîné sur toutes les lignes (actif, date) d'une classe d'actifs.

Trois « têtes » apprennent sur les mêmes variables :

* **direction, linéaire** — régression logistique régularisée : référence simple, difficile à surajuster ;
* **direction, arbres** — gradient boosting peu profond (HistGradientBoosting), fortement régularisé ;
* **volatilité** — régression de l'amplitude (haut/bas) de la barre suivante, rapportée à la volatilité connue. C'est la tête qui a
  presque toujours quelque chose à apprendre : l'agitation d'un marché est persistante, contrairement à son sens.

Chaque tête produit une COURBE D'APPRENTISSAGE mesurée hors échantillon (perte d'entraînement et de validation à chaque palier de
rounds). Elle est toujours calculée et conservée, que le modèle trouve un avantage de direction ou non : un modèle qui n'apprend rien
de la direction le montre par une courbe plate, pas par une courbe absente.

La direction est calibrée (Platt) sur une fenêtre distincte de l'entraînement : une probabilité annoncée de 52 % doit se réaliser
environ 52 fois sur 100. Sans signal, la probabilité calibrée reste près de la fréquence de hausse : c'est la réponse honnête.

L'estimation du rendement attendu et de son intervalle combine la direction calibrée et l'amplitude prédite par la tête volatilité.
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from .calibration import PlattCalibrator, logit, roc_auc, sigmoid

CANDIDATES = ("logit", "gbm", "avg")  # ordre de simplicité croissante (règle de l'écart-type)
EPS = 1e-6


@dataclass(frozen=True)
class LearnerConfig:
    dir_rounds_max: int = 240
    dir_lr: float = 0.05
    dir_max_depth: int = 3
    dir_max_leaf_nodes: int = 8
    dir_min_leaf: int = 300
    dir_l2: float = 5.0
    vol_rounds_max: int = 240
    vol_lr: float = 0.06
    vol_max_depth: int = 4
    vol_max_leaf_nodes: int = 15
    vol_min_leaf: int = 200
    vol_l2: float = 1.0
    lin_c_grid: tuple = (0.002, 0.02, 0.2)
    checkpoint_every: int = 10
    asset_weight_power: float = 0.5  # chaque actif pèse ~ n^(-0,5) : les très longs historiques ne dominent pas
    max_fit_rows: int = 300_000
    select_frac: float = 0.2  # part finale de la fenêtre d'ajustement réservée au choix du nombre de rounds
    min_rounds: int = 20
    cal_min_obs: int = 200
    seed: int = 0

    @classmethod
    def fast(cls, **kw) -> "LearnerConfig":
        base = dict(dir_rounds_max=120, vol_rounds_max=120, checkpoint_every=20, max_fit_rows=120_000, lin_c_grid=(0.01, 0.1))
        base.update(kw)
        return cls(**base)

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------------------------------------------------
# Pré-traitement
# ---------------------------------------------------------------------------------------------------------------------
class Scaler:
    """Centrage-réduction robuste (médiane, écart interquartile), bornage à ±5 écarts, valeurs manquantes → 0 (la médiane)."""

    def __init__(self):
        self.med: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Scaler":
        X = np.asarray(X, dtype=float)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # colonnes entièrement vides (volume absent) : médiane indéfinie, traitée plus bas
            med = np.nanmedian(X, axis=0)
            q25, q75 = np.nanpercentile(X, 25, axis=0), np.nanpercentile(X, 75, axis=0)
            sd = np.nanstd(X, axis=0)
        scale = (q75 - q25) / 1.349
        scale = np.where(np.isfinite(scale) & (scale > 1e-9), scale, np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0))
        self.med, self.scale = np.where(np.isfinite(med), med, 0.0), scale
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=float) - self.med) / self.scale
        Z = np.clip(Z, -5.0, 5.0)
        return np.nan_to_num(Z, nan=0.0, posinf=5.0, neginf=-5.0)


def log_loss(p: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    ll = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return float(np.average(ll, weights=w)) if w is not None else float(ll.mean())


def _r2(y: np.ndarray, pred: np.ndarray, ref: float | np.ndarray) -> float:
    den = float(np.sum((y - ref) ** 2))
    return float(1.0 - np.sum((y - pred) ** 2) / den) if den > 1e-12 else float("nan")


def asset_weights(codes: np.ndarray, power: float) -> np.ndarray:
    """Poids par ligne ∝ n_actif^(−power), normalisés à moyenne 1."""
    if len(codes) == 0:
        return np.zeros(0)
    counts = np.bincount(codes)
    w = counts[codes].astype(float) ** (-power)
    return w * (len(w) / w.sum())


def _improvement_z(p: np.ndarray, y: np.ndarray, prior: float, did: np.ndarray) -> float:
    """Amélioration moyenne de la perte par rapport à la fréquence de hausse, en écarts-types (agrégée par date)."""
    p = np.clip(p, EPS, 1.0 - EPS)
    ll_model = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    ll_prior = -(y * np.log(prior) + (1.0 - y) * np.log(1.0 - prior))
    uniq, inv = np.unique(did, return_inverse=True)
    if len(uniq) < 10:
        return 0.0
    d = np.bincount(inv, weights=ll_prior - ll_model) / np.bincount(inv)
    sd = d.std(ddof=1)
    return float(d.mean() / (sd / np.sqrt(len(d)))) if sd > 1e-12 else 0.0


def _smooth_argmin(vals: np.ndarray, k: int = 3) -> int:
    """Indice du minimum d'une courbe lissée (moyenne mobile centrée) : évite de retenir un creux dû au bruit."""
    v = np.asarray(vals, dtype=float)
    if len(v) < k + 1:
        return int(np.nanargmin(v))
    pad = np.pad(v, (k // 2, k // 2), mode="edge")
    sm = np.convolve(pad, np.ones(k) / k, mode="valid")
    return int(np.nanargmin(sm))


# ---------------------------------------------------------------------------------------------------------------------
# Modèle ajusté
# ---------------------------------------------------------------------------------------------------------------------
class FittedPooled:
    """Modèle commun ajusté : trois têtes, calibrateurs, distribution des rendements standardisés. Sérialisable (joblib)."""

    def __init__(self):
        self.scaler: Scaler | None = None
        self.lin: LogisticRegression | None = None
        self.gbm = None
        self.vol = None
        self.cals: dict[str, PlattCalibrator] = {}
        self.vol_mean: float = 0.0
        self.base_rate: float = 0.5
        self.dist: dict = {}
        self.curves: dict = {}
        self.cal_report: dict = {}
        self.config: dict = {}
        self.n_fit: int = 0
        self.n_cal: int = 0
        self.warnings: list[str] = []
        self.cols: np.ndarray | None = None  # colonnes de variables réellement utilisables (une variable entièrement vide, ex. le volume du forex, est écartée)

    def _sel(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return X if getattr(self, "cols", None) is None else X[:, self.cols]

    # -- prédictions ---------------------------------------------------------------------------------------------------
    def raw_scores(self, X: np.ndarray) -> dict[str, np.ndarray]:
        X = self._sel(X)
        p_lin = self.lin.predict_proba(self.scaler.transform(X))[:, 1]
        p_gbm = self.gbm.predict_proba(X.astype(np.float32))[:, 1]
        p_avg = sigmoid(0.5 * logit(p_lin) + 0.5 * logit(p_gbm))
        return {"logit": p_lin, "gbm": p_gbm, "avg": p_avg}

    def predict(self, X: np.ndarray) -> dict:
        raw = self.raw_scores(X)
        cal = {k: self.cals[k].predict(v) for k, v in raw.items()}
        y_vol = self.vol.predict(self._sel(X).astype(np.float32))
        s_hat = np.exp(np.clip(y_vol - self.vol_mean, -2.5, 2.5))
        return {"raw": raw, "cal": cal, "y_vol": y_vol, "s_hat": s_hat}


def _subsample(rows: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    if len(rows) <= max_rows:
        return rows
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(rows, size=max_rows, replace=False))


def fit_pooled(arrays: dict, rows_fit: np.ndarray, rows_cal: np.ndarray, purge: int, cfg: LearnerConfig, callback=None) -> FittedPooled:
    """Ajuste les trois têtes sur `rows_fit` (indices de lignes), calibre sur `rows_cal`.

    `arrays` : dictionnaire de tableaux numpy alignés sur les lignes du panel : X, up, y_vol, sig, date_id, code.
    Le nombre de rounds de chaque tête est choisi sur la fin de la fenêtre d'ajustement (purgée), puis la tête est ré-ajustée sur toute
    la fenêtre : la fenêtre de calibration et tout ce qui la suit ne servent ni à l'entraînement ni au choix du nombre de rounds.
    `callback(kind, info)` reçoit chaque palier des courbes (suivi en direct).
    """
    X_full, up, yv, did, code = arrays["X"], arrays["up"], arrays["y_vol"], arrays["date_id"], arrays["code"]
    rows_fit = _subsample(np.sort(rows_fit), cfg.max_fit_rows, cfg.seed)
    out = FittedPooled()
    out.config = cfg.as_dict()
    # Une variable entièrement vide (le volume n'existe pas dans les fichiers de forex de Yahoo ou de Stooq) ou constante ne porte aucune information
    # et fait échouer la construction des arbres : elle est écartée, et l'artefact retient les colonnes utilisées.
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        finite = np.isfinite(X_full[rows_fit])
        sd = np.nanstd(np.where(finite, X_full[rows_fit], np.nan), axis=0)
    keep = (finite.sum(axis=0) >= 50) & np.isfinite(sd) & (sd > 0)
    if keep.sum() < 5:
        raise ValueError("moins de 5 variables exploitables dans les données")
    out.cols = np.flatnonzero(keep)
    if (~keep).any():
        names_all = arrays.get("feature_names") or [f"x{i}" for i in range(X_full.shape[1])]
        out.warnings.append("variables écartées (vides ou constantes dans les données) : " + ", ".join(names_all[i] for i in np.flatnonzero(~keep)))
    X_all = X_full[:, out.cols]
    rr_pos = np.flatnonzero(out.cols == arrays.get("range_ref_col", -1))
    arrays = {**arrays, "X": X_all, "range_ref_col": int(rr_pos[0]) if len(rr_pos) else None}
    # -- fenêtres A (apprentissage) / B (choix du nombre de rounds), séparées par la purge -------------------------------------
    ids = np.unique(did[rows_fit])
    cut = ids[int(len(ids) * (1.0 - cfg.select_frac))]
    A = rows_fit[did[rows_fit] + purge < cut]
    B = rows_fit[did[rows_fit] >= cut]
    if len(A) < 500 or len(B) < 100 or len(np.unique(up[A])) < 2:
        raise ValueError(f"fenêtre d'entraînement trop courte ({len(A)} lignes d'apprentissage, {len(B)} de choix de rounds)")
    out.n_fit, out.n_cal = int(len(rows_fit)), int(len(rows_cal))
    out.base_rate = float(up[rows_fit].mean())
    wA, wB = asset_weights(code[A], cfg.asset_weight_power), asset_weights(code[B], cfg.asset_weight_power)
    wAB_rows = np.concatenate([A, B])
    wAB = asset_weights(code[wAB_rows], cfg.asset_weight_power)
    XA, XB = X_all[A], X_all[B]
    yA, yB = up[A], up[B]
    prior = float(np.average(yA, weights=wA))
    ll_prior = log_loss(np.full(len(yB), prior), yB)
    curves: dict = {"dir": {}, "vol": {}, "lin": {}, "base_rate": out.base_rate}

    # -- tête linéaire : choix de C sur B, ré-ajustement sur A+B ---------------------------------------------------------------
    sc = Scaler().fit(XA)
    ZA, ZB = sc.transform(XA), sc.transform(XB)
    lin_losses = []
    for c in cfg.lin_c_grid:
        m = LogisticRegression(C=c, solver="lbfgs", max_iter=300)
        m.fit(ZA, yA, sample_weight=wA)
        lin_losses.append(log_loss(m.predict_proba(ZB)[:, 1], yB))
    best_c = float(cfg.lin_c_grid[int(np.argmin(lin_losses))])
    curves["lin"] = {"C": [float(c) for c in cfg.lin_c_grid], "val_loss": lin_losses, "best_C": best_c, "base_loss": ll_prior}
    out.scaler = Scaler().fit(X_all[wAB_rows])
    out.lin = LogisticRegression(C=best_c, solver="lbfgs", max_iter=300).fit(out.scaler.transform(X_all[wAB_rows]), up[wAB_rows], sample_weight=wAB)
    if callback:
        callback("lin", {"best_C": best_c, "val_loss": float(min(lin_losses)), "base_loss": ll_prior})

    # -- tête arbres (direction) : un seul ajustement à `dir_rounds_max` ; paliers lus par predict « étagé » -------------------------
    def make_clf(rounds: int):
        return HistGradientBoostingClassifier(max_iter=int(rounds), learning_rate=cfg.dir_lr, max_depth=cfg.dir_max_depth, max_leaf_nodes=cfg.dir_max_leaf_nodes,
                                              min_samples_leaf=cfg.dir_min_leaf, l2_regularization=cfg.dir_l2, max_bins=63, early_stopping=False, random_state=cfg.seed)

    clf = make_clf(cfg.dir_rounds_max).fit(XA.astype(np.float32), yA, sample_weight=wA)
    sub = _subsample(np.arange(len(A)), 30_000, cfg.seed)
    XAs, yAs = XA[sub].astype(np.float32), yA[sub]
    XBf = XB.astype(np.float32)
    rounds, tr_ll, va_ll, va_auc, va_p = [], [], [], [], []
    stage_tr, stage_va = clf.staged_predict_proba(XAs), clf.staged_predict_proba(XBf)
    for i, (ptr, pva) in enumerate(zip(stage_tr, stage_va), start=1):
        if i % cfg.checkpoint_every == 0 or i == cfg.dir_rounds_max:
            rounds.append(i)
            tr_ll.append(log_loss(ptr[:, 1], yAs))
            va_ll.append(log_loss(pva[:, 1], yB))
            va_auc.append(roc_auc(pva[:, 1], yB))
            va_p.append(pva[:, 1].copy())
            if callback:
                callback("dir", {"round": i, "train_loss": tr_ll[-1], "val_loss": va_ll[-1], "val_auc": va_auc[-1], "base_loss": ll_prior})
    k = _smooth_argmin(va_ll)
    best_dir = int(rounds[k])
    # « a appris » = l'amélioration par rapport à la fréquence de hausse dépasse le bruit : écarts-types calculés PAR DATE (les marchés d'un même jour
    # ne sont pas indépendants) et seuil de 2 pour compenser le choix du meilleur palier parmi plusieurs
    z_dir = _improvement_z(va_p[k], yB, prior, did[B])
    learned_dir = bool(va_ll[k] < ll_prior and z_dir > 2.0)
    if not learned_dir:
        best_dir = cfg.min_rounds  # rien de généralisable au-delà de la fréquence de hausse : modèle volontairement très court
    curves["dir"] = {"rounds": rounds, "train_loss": tr_ll, "val_loss": va_ll, "val_auc": va_auc, "base_loss": ll_prior, "best_round": best_dir, "learned": learned_dir, "z": float(z_dir)}
    out.gbm = make_clf(best_dir).fit(X_all[wAB_rows].astype(np.float32), up[wAB_rows], sample_weight=wAB)

    # -- tête volatilité --------------------------------------------------------------------------------------------------------
    keepA, keepB = np.isfinite(yv[A]), np.isfinite(yv[B])
    A_v, B_v = A[keepA], B[keepB]
    yAv, yBv = yv[A_v], yv[B_v]
    ref_pers_B = float(np.mean(yAv))  # référence : moyenne d'apprentissage
    rr_col = arrays.get("range_ref_col")  # prévision naïve « l'amplitude de demain = la moyenne exponentielle des amplitudes récentes »
    pers_r2 = _r2(yBv, X_all[B_v][:, rr_col], ref_pers_B) if rr_col is not None and len(B_v) else float("nan")

    def make_reg(rounds: int):
        return HistGradientBoostingRegressor(loss="squared_error", max_iter=int(rounds), learning_rate=cfg.vol_lr, max_depth=cfg.vol_max_depth,
                                             max_leaf_nodes=cfg.vol_max_leaf_nodes, min_samples_leaf=cfg.vol_min_leaf, l2_regularization=cfg.vol_l2,
                                             max_bins=63, early_stopping=False, random_state=cfg.seed)

    reg = make_reg(cfg.vol_rounds_max).fit(X_all[A_v].astype(np.float32), yAv, sample_weight=asset_weights(code[A_v], cfg.asset_weight_power))
    sub_v = _subsample(np.arange(len(A_v)), 30_000, cfg.seed)
    XAvs, yAvs = X_all[A_v][sub_v].astype(np.float32), yAv[sub_v]
    XBv = X_all[B_v].astype(np.float32)
    vr, vtr, vva = [], [], []
    for i, (ptr, pva) in enumerate(zip(reg.staged_predict(XAvs), reg.staged_predict(XBv)), start=1):
        if i % cfg.checkpoint_every == 0 or i == cfg.vol_rounds_max:
            vr.append(i)
            vtr.append(_r2(yAvs, ptr, ref_pers_B))
            vva.append(_r2(yBv, pva, ref_pers_B))
            if callback:
                callback("vol", {"round": i, "train_r2": vtr[-1], "val_r2": vva[-1], "persistence_r2": pers_r2})
    kv = int(np.nanargmax(np.convolve(np.pad(np.nan_to_num(vva, nan=-1.0), (1, 1), mode="edge"), np.ones(3) / 3, mode="valid"))) if vva else 0
    best_vol = int(vr[kv]) if vr else cfg.min_rounds
    learned_vol = bool(vva and vva[kv] > 0.005)
    curves["vol"] = {"rounds": vr, "train_r2": vtr, "val_r2": vva, "persistence_r2": pers_r2, "best_round": best_vol, "learned": learned_vol}
    AB_v = np.concatenate([A_v, B_v])
    out.vol = make_reg(max(best_vol, cfg.min_rounds)).fit(X_all[AB_v].astype(np.float32), yv[AB_v], sample_weight=asset_weights(code[AB_v], cfg.asset_weight_power))
    out.vol_mean = float(np.mean(yv[AB_v]))
    out.curves = curves

    # -- calibration (fenêtre distincte) et distribution des rendements standardisés -------------------------------------------------
    rows_cal = np.asarray(rows_cal)
    if len(rows_cal) >= cfg.cal_min_obs and len(np.unique(up[rows_cal])) == 2:
        raw = out.raw_scores(X_full[rows_cal])
        for k_, p_ in raw.items():
            out.cals[k_] = PlattCalibrator().fit(p_, up[rows_cal])
        pr = out.predict(X_full[rows_cal])
        scale = arrays["sig"][rows_cal] * pr["s_hat"]
        u = arrays["fwd_ret"][rows_cal] / scale
        ok = np.isfinite(u)
        u = u[ok]
        upm = u > 0
        out.dist = {"gain_u": float(u[upm].mean()) if upm.any() else 0.0, "loss_u": float(-u[~upm].mean()) if (~upm).any() else 0.0,
                    "q05_u": float(np.quantile(u, 0.05)), "q95_u": float(np.quantile(u, 0.95)),
                    "es_lo_u": float(u[u <= np.quantile(u, 0.05)].mean()), "es_hi_u": float(u[u >= np.quantile(u, 0.95)].mean()), "n": int(len(u))}
    else:
        out.warnings.append(f"calibration impossible ({len(rows_cal)} observations) : probabilités brutes conservées")
        from .calibration import IdentityCalibrator

        for k_ in CANDIDATES:
            out.cals[k_] = IdentityCalibrator()
        out.dist = {"gain_u": 1.0, "loss_u": 1.0, "q05_u": -1.65, "q95_u": 1.65, "es_lo_u": -2.06, "es_hi_u": 2.06, "n": 0}
    return out
