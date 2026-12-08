"""Protocole de validation 0.3.0 : du jeu de données à une décision PROMOTE / KEEP_CHAMPION / NO_CHAMPION / INSUFFICIENT_EVIDENCE.

Ce module orchestre, dans l'ordre et sans retour en arrière :

  0. CONTRAT de prédiction et POLITIQUE (tous les seuils) fixés et hachés AVANT de voir un résultat ; protocole pré-enregistré ;
  1. DÉVELOPPEMENT par walk-forward purgé : chaque pli = entraînement → calibration → évaluation, sur des fenêtres distinctes ;
     réglage imbriqué ; candidats : régression logistique, arbres extrêmement aléatoires, gradient boosting, moyenne et
     empilement (stacking) à poids appris hors pli ;
  2. SÉLECTION sur le développement seul (règle de l'écart-type : le plus simple parmi les candidats équivalents) ; si aucun
     candidat n'est prometteur, le TEST FINAL N'EST PAS OUVERT (il reste disponible) ;
  3. TEST FINAL verrouillé : un modèle figé, une seule consultation journalisée ; critères préétablis, coûts de base / adverses /
     stress, références simples (passif, règle de tendance, liquidités), Sharpe déflaté avec le nombre d'essais journalisé,
     tests répétés corrigés ;
  4. DÉCISION tenant compte de la PUISSANCE : un test trop court pour détecter un avantage plausible ne conclut pas à
     « pas d'avantage » mais à « preuves insuffisantes ».

L'absence de signal est une sortie normale. Aucun modèle n'a besoin d'être promu pour que le système soit correct.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from . import __version__
from .backtest import ExecutionModel, apply_vol_target, run_backtest
from .bundle import BUNDLE_SCHEMA, score_bundle
from .calibration import (calibration_report, fit_calibrator, log_loss_vec, roc_auc)
from .cost_models import NOT_COVERED, SCENARIOS, estimated_costs, scenario_market
from .data import Dataset, data_fingerprint
from .ensemble import combine, stacked_oof, weight_stability
from .feature_engineering import (feature_columns, make_features, make_labels, schema_hash, trailing_base_rate, valid_rows)
from .importance import importance_stability, permutation_importance, standardized_coefficients
from .labeling import PredictionContract
from .metrics import ASSUMPTIONS, equal_risk_comparison, extended_metrics
from .models import BuyHold, Cash, Context, Momentum
from .registry import code_fingerprint, to_jsonable
from .return_models import (RETURN_KINDS, ExposurePolicy, MixtureReturn, UncondReturn, asymmetry_report, evaluate_return_distribution,
                            simulate_exposure)
from .stats import (bootstrap_auc, bootstrap_sharpe, deflated_sharpe_both, effective_sample_size, minimum_detectable_auc,
                    minimum_detectable_sharpe, moments, paired_sharpe_test, probability_of_backtest_overfitting)
from .train import DEFAULT_PARAMS, GRIDS, make_estimator
from .validation import (InsufficientDataError, LockedTest, LockedTestAlreadyOpened, ProtocolReuseError, ProtocolViolation, TrialLedger,
                         WalkForwardSpec, alpha_effective, make_split, nested_tune, protocol_hash)

PROTOCOL_CODE_VERSION = "0.3.0-protocol-1"
STATUSES = ("PROMOTE", "KEEP_CHAMPION", "NO_CHAMPION", "INSUFFICIENT_EVIDENCE")
COMPLEXITY = {"logit": 1, "et": 2, "gbm": 3, "avg": 4, "stack": 5}  # du plus simple au plus complexe


# ---------------------------------------------------------------------------
# Politique pré-enregistrée
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProtocolPolicy:
    """Tous les seuils du protocole. Toute modification change l'empreinte du protocole (donc exige un nouveau test final)."""

    # découpage
    final_test_bars: int = 500
    n_folds: int = 5
    eval_len: int = 126
    cal_len: int = 250
    min_train: int = 750
    embargo: int = 0
    # candidats
    models: tuple = ("logit", "et", "gbm")
    use_ensembles: bool = True
    tune: bool = True
    et_estimators: int = 120
    calibration: str = "platt"
    return_kinds: tuple = ("uncond", "ridge", "mixture", "qgbm")
    stack_shrink: float = 0.5
    dev_diagnostics: bool = True  # importance des variables et IC de pente en développement (inutiles aux simulations de masse)
    # niveaux de test
    alpha: float = 0.05
    screen_alpha: float = 0.20  # criblage en développement : décide seulement s'il vaut la peine d'ouvrir le test final
    # suffisance et puissance
    min_dev_obs: int = 500
    min_test_obs: int = 250
    min_n_eff_test: int = 150
    max_plausible_sharpe: float = 1.0  # Sharpe annualisé « plausible » qu'un test doit pouvoir détecter pour conclure à son absence
    power: float = 0.80
    # critères du test final
    min_auc_edge: float = 0.01  # AUC >= 0,5 + 0,01 : une différence minuscule n'est pas un avantage
    ece_max: float = 0.08
    coverage_low: float = 0.80
    coverage_high: float = 0.97
    dsr_min: float = 0.95
    min_positive_blocks: int = 3
    max_block_share: float = 0.60
    max_es_ratio: float = 1.5  # ES 5 % de la stratégie / ES 5 % du passif à volatilité égale
    max_drawdown: float = 0.30
    max_looks: int = 12
    # rééchantillonnage
    n_boot: int = 1000
    dev_boot: int = 300
    mean_block: int = 10
    seed: int = 0
    # exposition
    thr_mult: float = 1.0
    vol_target: float = 0.10
    max_leverage: float = 1.0
    es_budget: float = 0.02

    def __post_init__(self):
        if "mixture" not in self.return_kinds or "uncond" not in self.return_kinds:
            raise ValueError("return_kinds doit contenir 'mixture' (distribution) et 'uncond' (référence sans information)")
        if not self.models or any(m not in COMPLEXITY for m in self.models):
            raise ValueError(f"models doit être un sous-ensemble non vide de {tuple(k for k in COMPLEXITY if k not in ('avg', 'stack'))}")

    def as_dict(self) -> dict:
        d = asdict(self)
        d["models"], d["return_kinds"] = list(self.models), list(self.return_kinds)
        return d

    def spec(self) -> WalkForwardSpec:
        return WalkForwardSpec(self.n_folds, self.eval_len, self.cal_len, self.min_train, 2, self.embargo)

    def exposure(self) -> ExposurePolicy:
        return ExposurePolicy(self.thr_mult, self.vol_target, self.max_leverage, self.es_budget)

    @classmethod
    def fast(cls, **kw) -> "ProtocolPolicy":
        """Version allégée pour les simulations Monte-Carlo (mêmes critères, moins de modèles et de rééchantillonnages)."""
        base = dict(models=("logit", "et"), tune=False, et_estimators=40, return_kinds=("uncond", "mixture"), n_boot=300, dev_boot=150, dev_diagnostics=False)
        base.update(kw)
        return cls(**base)


# ---------------------------------------------------------------------------
# Préparation des données
# ---------------------------------------------------------------------------
@dataclass
class Prepared:
    dataset: Dataset
    contract: PredictionContract
    feats: pd.DataFrame
    cols: list
    X: np.ndarray
    y: np.ndarray
    z: np.ndarray
    ret: np.ndarray
    vol: np.ndarray
    ok_features: np.ndarray  # variables exploitables et volatilité > 0
    labelled: np.ndarray  # étiquette connue (rendement, direction et z finis)
    bench: np.ndarray  # fréquence de hausse glissante connue à chaque décision (référence naïve des probabilités)

    @property
    def n(self) -> int:
        return len(self.y)

    @property
    def usable(self) -> np.ndarray:
        return self.ok_features & self.labelled


def prepare(dataset: Dataset, contract: PredictionContract) -> Prepared:
    bars, market = dataset.bars, dataset.market
    feats = make_features(bars, market)
    cols = feature_columns(feats)
    X = feats[cols]
    if contract.feature_lag_bars:
        X = X.shift(contract.feature_lag_bars)  # disponibilité différée imposée par le contrat
    vol = feats["vol_ewma"]
    spec = contract.label_spec()
    lab = make_labels(bars, spec, vol)
    ok = valid_rows(X) & vol.notna().to_numpy() & (vol.to_numpy(float) > 0)
    y, z = lab["up"].to_numpy(float), lab["z"].to_numpy(float)
    labelled = np.isfinite(y) & np.isfinite(z)
    bench = trailing_base_rate(lab["up"], spec, 0.5).to_numpy(float)
    return Prepared(dataset, contract, feats, cols, X.to_numpy(float), y, z, lab["ret"].to_numpy(float), vol.to_numpy(float), ok, labelled, bench)


# ---------------------------------------------------------------------------
# Classifieurs
# ---------------------------------------------------------------------------
def _make_clf(kind: str, params: dict, seed: int, policy: ProtocolPolicy):
    if kind in ("logit", "gbm"):
        return make_estimator(kind, params, seed)
    if kind == "et":
        return ExtraTreesClassifier(n_estimators=policy.et_estimators, min_samples_leaf=int(params.get("min_samples_leaf", 60)), max_features=0.6,
                                    random_state=seed, n_jobs=1)
    raise ValueError(f"modèle inconnu : {kind}")


def _grid(kind: str, policy: ProtocolPolicy) -> list[dict]:
    if not policy.tune:
        return [dict(DEFAULT_PARAMS[kind]) if kind in DEFAULT_PARAMS else {"min_samples_leaf": 60}]
    if kind == "et":
        return [{"min_samples_leaf": 40}, {"min_samples_leaf": 120}]
    return [dict(g) for g in GRIDS[kind]]


def _fit_one(prep: Prepared, kind: str, rows_tr: np.ndarray, rows_ca: np.ndarray, policy: ProtocolPolicy, seed: int) -> dict:
    """Réglage imbriqué → entraînement → calibration sur la fenêtre de calibration (jamais sur l'entraînement)."""
    c = prep.contract

    def fit_predict(params, Xtr, ytr, Xva):
        return _make_clf(kind, params, seed, policy).fit(Xtr, ytr).predict_proba(Xva)[:, 1]

    params, table = nested_tune(fit_predict, _grid(kind, policy), prep.X, prep.y, rows_tr, c, lambda y, p: float(log_loss_vec(p, y).mean()))
    est = _make_clf(kind, params, seed, policy).fit(prep.X[rows_tr], prep.y[rows_tr])
    p_ca = est.predict_proba(prep.X[rows_ca])[:, 1]
    cal, warns = fit_calibrator(p_ca, prep.y[rows_ca], policy.calibration)
    return {"estimator": est, "calibrator": cal, "params": params, "tune": table, "warnings": warns}


def _blank_dist(n: int) -> dict:
    return {k: np.full(n, np.nan) for k in ("mean", "q05", "q50", "q95", "es_low", "es_up")}


def _store(dst: dict, rows: np.ndarray, d: dict) -> None:
    dst["mean"][rows], dst["q05"][rows], dst["q50"][rows], dst["q95"][rows] = d["mean"], d["q"][0.05], d["q"][0.5], d["q"][0.95]
    dst["es_low"][rows], dst["es_up"][rows] = d["es_low"], d["es_up"]


def _as_dist(store: dict, rows: np.ndarray) -> dict:
    return {"mean": store["mean"][rows], "q": {0.05: store["q05"][rows], 0.5: store["q50"][rows], 0.95: store["q95"][rows]},
            "es_low": store["es_low"][rows], "es_up": store["es_up"][rows]}


# ---------------------------------------------------------------------------
# Développement : walk-forward
# ---------------------------------------------------------------------------
def run_development(prep: Prepared, split, policy: ProtocolPolicy, seed: int) -> dict:
    """Prédictions hors pli de chaque modèle sur toutes les fenêtres d'évaluation, plus tout ce qu'il faut pour les juger."""
    n, kinds = prep.n, list(policy.models)
    p_raw = {k: np.full(n, np.nan) for k in kinds}
    p_cal = {k: np.full(n, np.nan) for k in kinds}
    fold_of = np.zeros(n, dtype=int)
    fold_start = {}
    ret_fits, fold_info, imp = [], [], {k: [] for k in kinds}
    base_dist = {rk: _blank_dist(n) for rk in policy.return_kinds if not RETURN_KINDS[rk].needs_p}
    for fold in split.folds:
        r_tr, r_ca, r_ev = fold.train_rows, fold.cal_rows, fold.eval_rows
        fold_of[r_ev], fold_start[fold.k] = fold.k, fold.eval_start
        info = {"k": fold.k, "n_train": int(len(r_tr)), "n_cal": int(len(r_ca)), "n_eval": int(len(r_ev)), "models": {}}
        for kind in kinds:
            fit = _fit_one(prep, kind, r_tr, r_ca, policy, seed)
            pr = fit["estimator"].predict_proba(prep.X[r_ev])[:, 1]
            p_raw[kind][r_ev], p_cal[kind][r_ev] = pr, fit["calibrator"].predict(pr)
            info["models"][kind] = {"params": fit["params"], "tune": fit["tune"], "calibration": fit["calibrator"].describe(), "warnings": fit["warnings"]}
            est, cal = fit["estimator"], fit["calibrator"]
            if policy.dev_diagnostics:
                imp[kind].append(permutation_importance(lambda A, est=est, cal=cal: cal.predict(est.predict_proba(A)[:, 1]), prep.X[r_ev], prep.y[r_ev], prep.cols, 2, seed + fold.k))
            if kind == "logit":
                info["models"][kind]["standardized_coefficients"] = standardized_coefficients(est, prep.cols)
        fits = {}
        for rk in policy.return_kinds:
            m = RETURN_KINDS[rk]().fit(prep.X[r_tr], prep.z[r_tr])
            fits[rk] = m
            if not m.needs_p:
                _store(base_dist[rk], r_ev, m.predict(prep.X[r_ev]))
        ret_fits.append(fits)
        fold_info.append(info)
    return {"p_raw": p_raw, "p_cal": p_cal, "fold_of": fold_of, "fold_start": fold_start, "ret_fits": ret_fits, "fold_info": fold_info,
            "importance": imp, "base_dist": base_dist}


def _dist_for_candidate(prep: Prepared, split, dev: dict, p: np.ndarray, kind: str = "mixture") -> dict:
    """Distribution des rendements (en unités de z) d'un candidat sur toutes les lignes d'évaluation, plis après plis."""
    store = _blank_dist(prep.n)
    for fold, fits in zip(split.folds, dev["ret_fits"]):
        r = fold.eval_rows
        m = fits[kind]
        _store(store, r, m.predict(prep.X[r], p[r]) if m.needs_p else m.predict(prep.X[r]))
    return store


def _net_on_oof(prep: Prepared, rows: np.ndarray, store: dict, policy: ProtocolPolicy, scenario: str, t_stop: int):
    """Rendements NETS simulés des expositions d'un candidat sur les fenêtres hors pli (le reste est à plat)."""
    bars, market = prep.dataset.bars, prep.dataset.market
    c_long, c_short = estimated_costs(bars, market, prep.contract.horizon, scenario)
    ex = simulate_exposure(_as_dist(store, rows), prep.vol[rows], c_long.to_numpy(float)[rows], c_short.to_numpy(float)[rows],
                           market.periods_per_year, policy.exposure(), market.allow_short)
    tgt = pd.Series(0.0, index=bars.index)
    tgt.iloc[rows] = ex["exposure"]
    res = run_backtest(bars, tgt, scenario_market(market, scenario), prep.contract.label_spec().execution(), 1.0, policy.max_leverage)
    t0, t1 = bars.index[rows.min()], bars.index[min(t_stop, len(bars) - 1)]
    net = res.net[(res.net.index >= t0) & (res.net.index < t1)]
    return net, ex, res


def evaluate_candidates(prep: Prepared, split, dev: dict, policy: ProtocolPolicy, seed: int) -> dict:
    """Mesures de développement de chaque candidat (modèles seuls, moyenne, empilement), toutes hors pli."""
    kinds = list(policy.models)
    rows = np.flatnonzero(dev["fold_of"] > 0)
    rows = rows[prep.labelled[rows]]
    y, z, bench = prep.y, prep.z, prep.bench
    P = {k: dev["p_cal"][k] for k in kinds}
    stack_info = None
    if policy.use_ensembles and len(kinds) >= 2:
        stack_info = stacked_oof(dev["p_cal"], y, dev["fold_of"], dev["fold_start"], prep.contract.purge, kinds, policy.stack_shrink)
        P["avg"] = stack_info["avg"]
        if len(split.folds) >= 3:
            P["stack"] = stack_info["stack"]
    out, nets = {}, {}
    ppy = prep.dataset.market.periods_per_year
    for c, p in P.items():
        ll_c, ll_b = log_loss_vec(p[rows], y[rows]), log_loss_vec(bench[rows], y[rows])
        d = ll_c - ll_b
        n_eff = effective_sample_size(d)
        gain, se = float(-d.mean()), float(d.std(ddof=1) / np.sqrt(max(n_eff, 2.0)))
        cal = calibration_report(p[rows], y[rows], bench[rows], n_boot=policy.dev_boot, mean_block=policy.mean_block, seed=seed,
                                 slope_boot=policy.dev_boot if policy.dev_diagnostics else 0)
        auc = bootstrap_auc(p[rows], y[rows], policy.dev_boot, policy.mean_block, seed)
        store = _dist_for_candidate(prep, split, dev, p)
        base = dev["base_dist"]["uncond"] if "uncond" in dev["base_dist"] else None
        dist_ev = evaluate_return_distribution(_as_dist(store, rows), z[rows], _as_dist(base, rows) if base is not None else None, policy.dev_boot,
                                               policy.mean_block, seed)
        net, ex, _ = _net_on_oof(prep, rows, store, policy, "base", split.t_lock)
        sd = float(net.std(ddof=1)) if len(net) > 2 else 0.0
        sr_bar = float(net.mean() / sd) if sd > 1e-12 else 0.0
        nets[c] = net
        out[c] = {"n": int(len(rows)), "gain_logloss": gain, "gain_se": se, "auc": auc["auc"], "auc_p": auc["p_value"], "calibration": cal, "distribution": dist_ev,
                  "net_sharpe": float(sr_bar * np.sqrt(ppy)), "sr_bar": sr_bar, "n_net": int(len(net)), "n_eff_net": effective_sample_size(net) if len(net) > 10 else float(len(net)),
                  "exposure_long_share": float((ex["side"] > 0).mean()), "exposure_short_share": float((ex["side"] < 0).mean()),
                  "flat_share": float((ex["side"] == 0).mean()), "complexity": COMPLEXITY.get(c, 9)}
    return {"candidates": out, "rows": rows, "P": P, "stack_info": stack_info, "nets": nets}


def select_candidate(cands: dict, kinds: list[str], policy: ProtocolPolicy, stack_stable: bool | None) -> dict:
    """Choix du candidat sur le DÉVELOPPEMENT seul. Règle de l'écart-type : le plus simple parmi ceux qui ne sont pas moins bons
    que le meilleur d'un écart-type. Un ensemble n'est éligible que s'il bat le meilleur modèle seul (log-loss ET Sharpe net)."""
    singles = [c for c in cands if c in kinds]
    best = max(cands, key=lambda c: cands[c]["gain_logloss"])
    best_single = max(singles, key=lambda c: cands[c]["gain_logloss"])

    def eligible(c: str) -> bool:
        if c in kinds:
            return True
        ok = cands[c]["gain_logloss"] > cands[best_single]["gain_logloss"] and cands[c]["net_sharpe"] >= cands[best_single]["net_sharpe"]
        if c == "stack":
            ok = ok and cands["stack"]["gain_logloss"] >= cands.get("avg", cands["stack"])["gain_logloss"] and stack_stable is not False
        return ok

    near = [c for c in cands if cands[c]["gain_logloss"] >= cands[best]["gain_logloss"] - cands[best]["gain_se"] and eligible(c)]
    chosen = min(near, key=lambda c: (cands[c]["complexity"], -cands[c]["gain_logloss"])) if near else best_single
    promising = bool(cands[chosen]["auc_p"] < policy.screen_alpha and cands[chosen]["auc"] > 0.5)
    why = (f"meilleur gain de log-loss : {best} ; règle de l'écart-type → {chosen}" +
           ("" if eligible(best) else f" ({best} non éligible : ne bat pas le meilleur modèle seul en log-loss et en Sharpe net)"))
    return {"chosen": chosen, "best_by_gain": best, "best_single": best_single, "promising": promising,
            "screen": {"auc": cands[chosen]["auc"], "auc_p": cands[chosen]["auc_p"], "screen_alpha": policy.screen_alpha}, "rationale": why}


# ---------------------------------------------------------------------------
# Test final : modèle figé, références, critères
# ---------------------------------------------------------------------------
def _ts(index: pd.DatetimeIndex, pos: int) -> str:
    return pd.Timestamp(index[min(max(int(pos), 0), len(index) - 1)]).isoformat()


def _train_final(prep: Prepared, split, policy: ProtocolPolicy, seed: int, chosen: str, kinds: list[str], stack_info: dict | None, phash: str) -> dict:
    """Entraîne, calibre et fige le candidat retenu AVANT le test final (aucune donnée du test final n'y entre)."""
    fin = split.final
    members = list(kinds) if chosen in ("avg", "stack") else [chosen]
    clfs = {k: _fit_one(prep, k, fin.train_rows, fin.cal_rows, policy, seed) for k in members}
    if chosen == "stack" and stack_info is not None:
        weights = [stack_info["final_weights"][k] for k in members]
    else:
        weights = [1.0 / len(members)] * len(members)
    mix = MixtureReturn().fit(prep.X[fin.train_rows], prep.z[fin.train_rows])
    base = UncondReturn().fit(prep.X[fin.train_rows], prep.z[fin.train_rows])
    bars, c = prep.dataset.bars, prep.contract
    label, tr = c.label_spec(), fin.train_rows
    z_tr = prep.z[tr]
    bundle = {
        "schema_version": BUNDLE_SCHEMA, "kind": "bundle", "method": chosen if chosen in ("avg", "stack") else "single",
        "contract": c.as_dict(), "contract_hash": c.hash(), "protocol_hash": phash, "label": label.as_dict(),
        "feature_columns": prep.cols, "feature_lag_bars": c.feature_lag_bars, "schema_hash": schema_hash(prep.cols, label),
        "classifiers": {k: {"estimator": v["estimator"], "calibrator": v["calibrator"], "params": v["params"]} for k, v in clfs.items()},
        "ensemble": {"method": chosen if chosen in ("avg", "stack") else "single", "members": members, "weights": [float(w) for w in weights]},
        "return_model": {"kind": "mixture", "model": mix, "baseline": base},
        "decision": {**asdict(policy.exposure()), "cost_scenario": "base"},
        "base_rate": float(prep.y[tr].mean()), "gain_z": float(z_tr[z_tr > 0].mean()) if np.any(z_tr > 0) else 0.0,
        "loss_z": float((-z_tr[z_tr < 0]).mean()) if np.any(z_tr < 0) else 0.0,
        "reference": {"columns": prep.cols, "values": prep.X[tr][-5000:].astype(np.float32)},
        "train": {"market": prep.dataset.market.name, "symbol": prep.dataset.symbol, "train_start": _ts(bars.index, tr[0]),
                  "train_last_label_row": _ts(bars.index, tr[-1]), "cutoff": _ts(bars.index, split.t_lock - 1), "cutoff_pos": int(split.t_lock - 1),
                  "n_rows": int(len(tr)), "n_cal_rows": int(len(fin.cal_rows)), "data_hash": data_fingerprint(bars.iloc[: split.t_lock]),
                  "code_version": code_fingerprint(), "package_version": __version__},
    }
    return {"bundle": bundle, "clfs": clfs, "base": base}


def _reference_nets(prep: Prepared, t0, policy: ProtocolPolicy) -> dict:
    """Références sur la même fenêtre et dans les mêmes conditions d'exécution : passif, liquidités, règle de tendance simple."""
    bars, market = prep.dataset.bars, prep.dataset.market
    exe, ppy = prep.contract.label_spec().execution(), market.periods_per_year
    ctx = Context(bars, prep.feats, market, exe)
    vol = pd.Series(prep.vol, index=bars.index)
    out = {}
    for name, strat in (("passif", BuyHold()), ("cash", Cash()), ("regle_simple", Momentum(250))):
        tgt = strat.target(ctx)
        if strat.active:
            tgt = apply_vol_target(tgt, vol, ppy, policy.vol_target, policy.max_leverage)
        res = run_backtest(bars, tgt.where(tgt.index >= t0, 0.0), market, exe, 1.0, policy.max_leverage)
        out[name] = {"net": res.net[res.net.index >= t0], "metrics": extended_metrics(res, start=t0)}
    return out


def _criterion(cid: str, label: str, passed: bool, value, threshold, detail: str = "") -> dict:
    return {"id": cid, "label": label, "passed": bool(passed), "value": value, "threshold": threshold, "detail": detail}


def _evaluate_on_final(prep: Prepared, split, policy: ProtocolPolicy, seed: int, frame: pd.DataFrame, base_final: UncondReturn, refs: dict,
                       alpha_eff: float, trials: list, n_overlap: int, dev_obs_ok: bool) -> dict:
    """Évalue un jeu de prédictions figées sur le test final, avec tous les critères préétablis."""
    bars, market = prep.dataset.bars, prep.dataset.market
    ppy, t0 = market.periods_per_year, bars.index[split.t_lock]
    exe = prep.contract.label_spec().execution()
    tgt = frame["target"].where(frame.index >= t0, 0.0)
    nets, mets = {}, {}
    for sc in ("base", "adverse", "stress"):
        res = run_backtest(bars, tgt, scenario_market(market, sc), exe, 1.0, policy.max_leverage)
        nets[sc], mets[sc] = res.net[res.net.index >= t0], extended_metrics(res, start=t0)
    hold = nets["base"]
    n_obs = int(len(hold))
    sd = float(hold.std(ddof=1)) if n_obs > 2 else 0.0
    sr_bar = float(hold.mean() / sd) if sd > 1e-12 else 0.0
    skew_, kurt_ = moments(hold) if n_obs > 3 else (0.0, 3.0)
    n_eff = effective_sample_size(hold) if n_obs > 10 else float(n_obs)
    bs = bootstrap_sharpe(hold.to_numpy(), ppy, policy.n_boot, policy.mean_block, seed)
    vs_pass = paired_sharpe_test(hold.to_numpy(), refs["passif"]["net"].reindex(hold.index).fillna(0.0).to_numpy(), ppy, policy.n_boot, policy.mean_block, seed)
    vs_rule = paired_sharpe_test(hold.to_numpy(), refs["regle_simple"]["net"].reindex(hold.index).fillna(0.0).to_numpy(), ppy, policy.n_boot, policy.mean_block, seed)
    eq = equal_risk_comparison(hold, refs["passif"]["net"], ppy)
    dsr = deflated_sharpe_both(sr_bar, max(n_eff, 3.0), skew_, kurt_, trials, len(trials))
    psr = float(__import__("mmlab.stats", fromlist=["prob_sharpe_ratio"]).prob_sharpe_ratio(sr_bar, 0.0, max(n_eff, 3.0), skew_, kurt_))

    n = prep.n
    rows = np.flatnonzero((np.arange(n) >= split.t_lock) & prep.usable)
    p, y, bench = frame["p_up_calibrated"].to_numpy(float)[rows], prep.y[rows], prep.bench[rows]
    cal = calibration_report(p, y, bench, n_boot=policy.n_boot, mean_block=policy.mean_block, seed=seed)
    auc = bootstrap_auc(p, y, policy.n_boot, policy.mean_block, seed)
    vol = prep.vol[rows]
    dist = {"mean": frame["expected_return"].to_numpy(float)[rows] / vol,
            "q": {0.05: frame["q05"].to_numpy(float)[rows] / vol, 0.5: frame["q50"].to_numpy(float)[rows] / vol, 0.95: frame["q95"].to_numpy(float)[rows] / vol},
            "es_low": frame["es_long"].to_numpy(float)[rows] / vol, "es_up": -frame["es_short"].to_numpy(float)[rows] / vol}
    bdist = base_final.predict(prep.X[rows])
    rdist = evaluate_return_distribution(dist, prep.z[rows], bdist, policy.n_boot, policy.mean_block, seed)
    d_loss = log_loss_vec(p, y) - log_loss_vec(bench, y)  # < 0 : le modèle fait mieux que la fréquence connue
    monitor_reference = {"n": int(len(d_loss)), "mean": float(d_loss.mean()) if len(d_loss) else None,
                         "std": float(d_loss.std(ddof=1)) if len(d_loss) > 2 else None, "sample": [round(float(v), 8) for v in d_loss],
                         "net_sample": [round(float(v), 8) for v in hold.to_numpy()]}  # rendements nets du test final : référence du suivi économique
    mde_s = minimum_detectable_sharpe(n_eff, ppy, alpha_eff, policy.power)
    mde_a = minimum_detectable_auc(max(len(rows), 10) * (n_eff / max(n_obs, 1)), float(np.nanmean(y)) if len(y) else 0.5, alpha_eff, policy.power)

    blocks = mets["base"]["subperiods"]
    es_s, es_p = eq["strategy"]["es_5pct"], eq["passive_equal_vol"]["es_5pct"]
    es_ratio = float(es_s / es_p) if es_p is not None and es_p < -1e-12 and es_s is not None else 0.0
    sh = {k: float(mets[k]["sharpe"]) for k in mets}
    ece, slope = cal["calibration"]["ece"], cal["calibration"]["slope"]["slope"]
    cov = rdist["coverage_90"]
    crit = [
        _criterion("data_sufficient", "Assez d'observations pour conclure", dev_obs_ok and len(rows) >= policy.min_test_obs and n_eff >= policy.min_n_eff_test,
                   {"n_test": int(len(rows)), "n_eff": round(n_eff, 1)}, {"min_test_obs": policy.min_test_obs, "min_n_eff": policy.min_n_eff_test}),
        _criterion("discrimination", "Discrimination : AUC au-dessus du hasard d'un écart minimal, significative", auc["p_value"] < alpha_eff and auc["auc"] >= 0.5 + policy.min_auc_edge,
                   {"auc": auc["auc"], "p": auc["p_value"]}, {"alpha": alpha_eff, "auc_min": 0.5 + policy.min_auc_edge}),
        _criterion("calibration", "Calibration : pas pire que la fréquence connue, ECE bornée, pente positive",
                   (cal["calibration"]["p_worse"] >= policy.alpha) and (np.isfinite(ece) and ece <= policy.ece_max) and (np.isfinite(slope) and slope > 0),
                   {"p_worse": cal["calibration"]["p_worse"], "ece": ece, "slope": slope}, {"p_worse_min": policy.alpha, "ece_max": policy.ece_max, "slope_min": 0.0}),
        _criterion("return_distribution", "Distribution des rendements : couverture honnête, pas pire que la référence sans information, information de classement positive",
                   policy.coverage_low <= cov <= policy.coverage_high and rdist.get("pinball_skill_mean", -1) >= 0 and rdist.get("ic_spearman", -1) > 0,
                   {"coverage_90": cov, "pinball_skill": rdist.get("pinball_skill_mean"), "ic": rdist.get("ic_spearman")},
                   {"coverage": [policy.coverage_low, policy.coverage_high], "pinball_skill_min": 0.0, "ic_min": 0.0}),
        _criterion("net_sharpe", "Sharpe net (coûts de base) > 0 et significatif", bs["sharpe"] > 0 and bs["p_value"] < alpha_eff,
                   {"sharpe": bs["sharpe"], "p": bs["p_value"], "ci": [bs["ci_low"], bs["ci_high"]]}, {"alpha": alpha_eff}),
        _criterion("dsr", "Sharpe déflaté (nombre d'essais journalisé) ≥ seuil", dsr["dsr"] >= policy.dsr_min,
                   {"dsr": dsr["dsr"], "retenu": dsr["retenu"], "n_trials": dsr["n_trials"]}, {"dsr_min": policy.dsr_min}),
        _criterion("beats_passive", "Surpasse le passif (test apparié)", vs_pass["p_value"] < alpha_eff, {"p": vs_pass["p_value"], "diff_sharpe": vs_pass["diff"]}, {"alpha": alpha_eff}),
        _criterion("beats_rule", "Surpasse la règle de tendance simple (test apparié)", vs_rule["p_value"] < alpha_eff, {"p": vs_rule["p_value"], "diff_sharpe": vs_rule["diff"]}, {"alpha": alpha_eff}),
        _criterion("adverse_costs", "Sharpe net > 0 avec des coûts défavorables", sh["adverse"] > 0, {"adverse": sh["adverse"], "stress": sh["stress"]}, {"min": 0.0},
                   "le scénario stress est rapporté mais n'est pas bloquant"),
        _criterion("tail_risk", "Risque de queue : ES 5 % et drawdown dans les limites", es_ratio <= policy.max_es_ratio and mets["base"]["max_dd"] >= -policy.max_drawdown,
                   {"es_ratio_vs_passive_equal_vol": es_ratio, "max_dd": mets["base"]["max_dd"]}, {"max_es_ratio": policy.max_es_ratio, "max_drawdown": policy.max_drawdown}),
        _criterion("stability", "Résultat non concentré sur un seul épisode",
                   blocks["n_positive"] >= policy.min_positive_blocks and blocks["max_share"] <= policy.max_block_share,
                   {"n_positive": blocks["n_positive"], "max_share": blocks["max_share"]}, {"min_positive": policy.min_positive_blocks, "max_share": policy.max_block_share}),
        _criterion("looks", "Fenêtre finale non épuisée par des consultations répétées", n_overlap + 1 <= policy.max_looks, {"looks": n_overlap + 1}, {"max_looks": policy.max_looks}),
    ]
    return {"criteria": crit, "passed": bool(all(c["passed"] for c in crit)), "failed": [c["id"] for c in crit if not c["passed"]],
            "n_obs": n_obs, "n_eff": n_eff, "sr_bar": sr_bar, "sharpe": bs, "psr_vs_zero": psr, "dsr": dsr, "metrics": mets, "equal_risk": eq,
            "discrimination": {**auc, "mde_auc": mde_a}, "calibration": cal, "return_distribution": rdist, "asymmetry": asymmetry_report(dist),
            "vs_passive": vs_pass, "vs_rule": vs_rule, "power": {"mde_sharpe_annual": mde_s, "max_plausible_sharpe": policy.max_plausible_sharpe,
                                                                "adequate": bool(mde_s <= policy.max_plausible_sharpe), "alpha": alpha_eff, "power": policy.power,
                                                                "bars_needed_for_plausible_sharpe": int(np.ceil(((__import__("scipy.stats", fromlist=["norm"]).norm.ppf(1 - alpha_eff)
                                                                                                                 + __import__("scipy.stats", fromlist=["norm"]).norm.ppf(policy.power)) ** 2)
                                                                                                                * ppy / policy.max_plausible_sharpe ** 2 * (n_obs / max(n_eff, 1.0))))},
                "monitor_reference": monitor_reference,
            "references": {k: v["metrics"] for k, v in refs.items()}, "nets": nets}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
@dataclass
class ProtocolResult:
    status: str
    report: dict
    bundle: dict | None = None
    frame: pd.DataFrame | None = None
    champion_confirmed: bool | None = None
    ledger: TrialLedger | None = field(default=None, repr=False)

    @property
    def promoted(self) -> bool:
        return self.status == "PROMOTE" and not self.report.get("reproduction", False)


def _result(status: str, report: dict, **kw) -> ProtocolResult:
    if status not in STATUSES:
        raise ValueError(status)
    report["status"] = status
    return ProtocolResult(status, report, **kw)


def run_protocol(dataset: Dataset, contract: PredictionContract, policy: ProtocolPolicy | None = None, ledger: TrialLedger | None = None,
                 champion: dict | None = None, family_size: int = 1, reproduction: bool = False, study: str | None = None) -> ProtocolResult:
    """Exécute le protocole complet sur un jeu de données et retourne la décision, le rapport et (si un candidat existe) son artefact.

    `champion` : artefact (bundle) du champion en place ; il est re-validé sur le MÊME test final. `family_size` : nombre
    d'hypothèses (instruments × horizons) testées ensemble dans l'étude, pour la correction des tests multiples.
    `reproduction` : rejoue une analyse déjà consultée (audit) ; le résultat ne peut pas promouvoir un modèle.
    """
    t_start = time.time()
    policy = policy or ProtocolPolicy()
    ledger = ledger or TrialLedger()
    bars, market = dataset.bars, dataset.market
    seed, kinds = policy.seed, list(policy.models)
    study = study or contract.family
    phash = protocol_hash(contract, policy.as_dict(), PROTOCOL_CODE_VERSION)
    ledger.register_protocol(phash, contract.hash(), {"contract": contract.as_dict(), "policy": policy.as_dict(), "code": PROTOCOL_CODE_VERSION,
                                                      "registered_before_final_test": True})
    report: dict = {
        "package_version": __version__, "protocol_code_version": PROTOCOL_CODE_VERSION, "protocol_hash": phash, "reproduction": bool(reproduction),
        "contract": contract.as_dict(), "contract_hash": contract.hash(), "contract_description": contract.describe(), "policy": policy.as_dict(),
        "study": study, "instrument": dataset.symbol, "market": market.name, "family_size": int(family_size), "assumptions": ASSUMPTIONS,
        "not_covered": list(NOT_COVERED), "cost_scenarios": {k: v.description for k, v in SCENARIOS.items()},
        "data": {"n_bars": int(len(bars)), "start": _ts(bars.index, 0), "end": _ts(bars.index, len(bars) - 1), "fingerprint": data_fingerprint(bars)[:16]},
        "warnings": [],
    }
    has_champion = champion is not None

    def idle(reason: str, code: str) -> ProtocolResult:
        report["reasons"] = [code]
        report["explanation"] = reason
        report["seconds"] = round(time.time() - t_start, 2)
        return _result("KEEP_CHAMPION" if has_champion else "INSUFFICIENT_EVIDENCE", report, ledger=ledger)

    q = getattr(dataset, "quality", None)
    if q is not None and not getattr(q, "ok", True):
        return idle(f"qualité des données bloquante : {q.summary()}", "DATA_QUALITY_BLOCKING")
    prep = prepare(dataset, contract)
    try:
        split = make_split(prep.usable, contract, policy.spec(), policy.final_test_bars)
    except InsufficientDataError as exc:
        return idle(str(exc), "INSUFFICIENT_DATA_FOR_SPLIT")
    report["split"] = split.summary(bars.index)

    # -- 1. développement ------------------------------------------------------------------------------
    t1 = time.time()
    dev = run_development(prep, split, policy, seed)
    ev = evaluate_candidates(prep, split, dev, policy, seed)
    cands = ev["candidates"]
    dev_n = len(ev["rows"])
    stab = weight_stability(ev["stack_info"]["weights"]) if ev["stack_info"] else None
    sel = select_candidate(cands, kinds, policy, stab["stable"] if stab else None)
    nets_df = pd.concat(ev["nets"], axis=1).dropna() if len(ev["nets"]) > 1 else None
    pbo = probability_of_backtest_overfitting(nets_df.to_numpy(), 10) if nets_df is not None and len(nets_df) >= 200 else {"pbo": float("nan"), "note": "trop peu d'essais ou d'observations"}
    for k, info in enumerate(dev["fold_info"]):
        for kind, m in info["models"].items():
            ledger.record_trial(study, dataset.symbol, phash, "inner_cv", f"{kind}@fold{info['k']}", config={"params": m["params"], "grid": m["tune"]}, seed=seed)
    for c, m in cands.items():
        ledger.record_trial(study, dataset.symbol, phash, "candidate", c, config={"members": kinds if c in ("avg", "stack") else [c]},
                            windows={"dev": [report["split"]["dev"][0], report["split"]["dev"][1]]}, seed=seed,
                            metrics={"sr_bar": m["sr_bar"], "net_sharpe": m["net_sharpe"], "gain_logloss": m["gain_logloss"], "auc": m["auc"]},
                            status="kept" if c == sel["chosen"] else "rejected", reason="" if c == sel["chosen"] else "non retenu par la règle de sélection (développement)")
    trials = ledger.sharpe_trials(study)
    report["development"] = {
        "n_oof_obs": int(dev_n), "folds": dev["fold_info"], "candidates": {c: {k: v for k, v in m.items()} for c, m in cands.items()},
        "selection": sel, "ensemble_weights": ({"history": ev["stack_info"]["weights"], "final": ev["stack_info"]["final_weights"], "stability": stab} if ev["stack_info"] else None),
        "feature_importance": {k: importance_stability(v) for k, v in dev["importance"].items()}, "pbo": pbo,
        "trials_logged": int(len(trials)), "seconds": round(time.time() - t1, 2),
    }
    dev_ok = dev_n >= policy.min_dev_obs
    chosen = sel["chosen"]

    # -- 2. criblage : le test final n'est ouvert que si un candidat est prometteur ---------------------------
    if not dev_ok:
        report["final_opened"] = False
        return idle(f"{dev_n} observations hors pli < minimum {policy.min_dev_obs} : développement trop court pour conclure", "DEV_TOO_SHORT")
    if not sel["promising"]:
        report["final_opened"] = False
        report["power_dev"] = {"mde_sharpe_annual": minimum_detectable_sharpe(cands[chosen]["n_eff_net"], market.periods_per_year, policy.alpha, policy.power),
                               "max_plausible_sharpe": policy.max_plausible_sharpe}
        adequate = report["power_dev"]["mde_sharpe_annual"] <= policy.max_plausible_sharpe
        report["reasons"] = ["NO_PROMISING_CANDIDATE_IN_DEVELOPMENT"] + ([] if adequate else ["LOW_POWER"])
        report["explanation"] = ("Aucun candidat ne classe la direction mieux que le hasard en développement : le test final n'a pas été ouvert (il reste disponible). " +
                                 ("Le développement avait la puissance de détecter un avantage plausible : aucun avantage démontré."
                                  if adequate else "Mais le développement est trop court pour détecter un avantage plausible : absence de preuve, pas preuve d'absence."))
        report["seconds"] = round(time.time() - t_start, 2)
        status = "KEEP_CHAMPION" if has_champion else ("NO_CHAMPION" if adequate else "INSUFFICIENT_EVIDENCE")
        return _result(status, report, ledger=ledger)

    # -- 3. test final verrouillé ----------------------------------------------------------------------------
    f_start, f_end = _ts(bars.index, split.t_lock), _ts(bars.index, len(bars) - 1)
    lock = LockedTest(ledger, dataset.symbol, contract.hash(), phash, f_start, f_end)
    try:
        opened = lock.open("décision", reproduction=reproduction)
    except (LockedTestAlreadyOpened, ProtocolReuseError) as exc:
        report["final_opened"] = False
        report["blocked"] = type(exc).__name__
        return idle(str(exc), "LOCKED_TEST_BLOCKED")
    n_overlap = int(opened["n_overlap"])
    alpha_eff = alpha_effective(policy.alpha, n_overlap) / max(int(family_size), 1)
    t2 = time.time()
    fin = _train_final(prep, split, policy, seed, chosen, kinds, ev["stack_info"], phash)
    bundle = fin["bundle"]
    frame = score_bundle(bundle, bars, market)
    t0 = bars.index[split.t_lock]
    refs = _reference_nets(prep, t0, policy)
    evalc = _evaluate_on_final(prep, split, policy, seed, frame, fin["base"], refs, alpha_eff, trials, n_overlap, dev_ok)
    champ_eval, vs_champ = None, None
    if has_champion:
        cframe = score_bundle(champion, bars, market)
        champ_eval = _evaluate_on_final(prep, split, policy, seed, cframe, fin["base"], refs, alpha_eff, trials, n_overlap, dev_ok)
        a, b = evalc["nets"]["base"], champ_eval["nets"]["base"].reindex(evalc["nets"]["base"].index).fillna(0.0)
        vs_champ = paired_sharpe_test(a.to_numpy(), b.to_numpy(), market.periods_per_year, policy.n_boot, policy.mean_block, seed)
    ledger.record_trial(study, dataset.symbol, phash, "final_test", chosen, config={"window": [f_start, f_end], "n_overlap": n_overlap}, seed=seed,
                        metrics={"sr_bar": evalc["sr_bar"], "sharpe": evalc["sharpe"]["sharpe"], "p": evalc["sharpe"]["p_value"], "passed": evalc["passed"]},
                        status="kept" if evalc["passed"] else "rejected", reason=",".join(evalc["failed"]))

    # -- 4. décision, avec la puissance --------------------------------------------------------------------------
    power_ok = evalc["power"]["adequate"]
    cand_pass = evalc["passed"]
    champ_confirmed = bool(champ_eval["passed"]) if champ_eval else None
    beats_champ = True if not has_champion or not champ_confirmed else bool(vs_champ["p_value"] < alpha_eff)
    reasons = []
    if cand_pass and beats_champ:
        status = "PROMOTE"
        reasons.append("ALL_CRITERIA_PASSED")
    elif has_champion:
        status = "KEEP_CHAMPION"
        reasons += ["CANDIDATE_FAILED:" + ",".join(evalc["failed"])] if not cand_pass else ["CANDIDATE_DOES_NOT_BEAT_CHAMPION"]
    else:
        status = "NO_CHAMPION" if power_ok else "INSUFFICIENT_EVIDENCE"
        reasons += ["CANDIDATE_FAILED:" + ",".join(evalc["failed"])]
        if not power_ok:
            reasons.append("LOW_POWER")
    explanation = {
        "PROMOTE": "Tous les critères préétablis sont satisfaits sur un test final jamais consulté.",
        "KEEP_CHAMPION": "Le champion en place est conservé : le candidat n'a pas démontré mieux.",
        "NO_CHAMPION": "Test final de puissance suffisante : aucun avantage démontré. Aucun modèle n'est déployé.",
        "INSUFFICIENT_EVIDENCE": ("Test final trop court pour détecter un avantage plausible (Sharpe minimal détectable "
                                  f"{evalc['power']['mde_sharpe_annual']:.2f} > {policy.max_plausible_sharpe:.2f}) : absence de preuve, pas preuve d'absence."),
    }[status]
    report["final_opened"] = True
    report["final"] = {"window": [f_start, f_end], "n_overlap_prior_looks": n_overlap, "alpha_effective": alpha_eff, "chosen": chosen,
                       "criteria": evalc["criteria"], "failed": evalc["failed"], "sharpe": evalc["sharpe"], "psr_vs_zero": evalc["psr_vs_zero"],
                       "dsr": evalc["dsr"], "metrics": evalc["metrics"], "equal_risk": evalc["equal_risk"], "discrimination": evalc["discrimination"],
                       "calibration": evalc["calibration"], "return_distribution": evalc["return_distribution"], "asymmetry": evalc["asymmetry"],
                       "vs_passive": evalc["vs_passive"], "vs_rule": evalc["vs_rule"], "power": evalc["power"], "references": evalc["references"],
                       "monitor_reference": evalc["monitor_reference"],
                       "champion": ({"confirmed": champ_confirmed, "failed": champ_eval["failed"], "p_candidate_vs_champion": vs_champ["p_value"]} if champ_eval else None),
                       "seconds": round(time.time() - t2, 2)}
    report["multiplicity"] = {"trials_logged": int(len(ledger.sharpe_trials(study))), "family_size": int(family_size), "prior_overlapping_looks": n_overlap,
                              "alpha": policy.alpha, "alpha_effective": alpha_eff, "correction": "Bonferroni sur les consultations chevauchantes et la taille de la famille"}
    report["reasons"], report["explanation"] = reasons, explanation
    report["bundle_summary"] = {"method": bundle["method"], "members": bundle["ensemble"]["members"], "weights": bundle["ensemble"]["weights"],
                                "params": {k: v["params"] for k, v in bundle["classifiers"].items()},
                                "calibration": {k: v["calibrator"].describe() for k, v in bundle["classifiers"].items()}, "train": bundle["train"]}
    report["seconds"] = round(time.time() - t_start, 2)
    return _result(status, report, bundle=bundle, frame=frame, champion_confirmed=champ_confirmed, ledger=ledger)
