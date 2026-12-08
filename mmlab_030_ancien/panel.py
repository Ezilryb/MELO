"""Protocole MULTI-ACTIFS (« panel ») 0.1.0 : un seul modèle, appris sur tous les actifs d'un marché à la fois.

Pourquoi : sur un seul actif en barres quotidiennes, le test final est trop court pour détecter un avantage plausible
(`INSUFFICIENT_EVIDENCE` permanent) et les actifs récents n'ont pas assez d'historique. Ici, les observations de tous les
actifs sont empilées (même variables, aucune identité d'actif donnée au modèle) et le découpage chronologique se fait
PAR DATE, identique pour tous les actifs : aucun actif ne « voit » le futur d'un autre.

Ce module N'ALTÈRE aucun module existant : il réutilise les variables, le contrat, le découpage purgé, les coûts, le simulateur,
les tests statistiques et la règle de sélection de `protocol.py`.

Ce qui change par rapport au protocole mono-actif (voir `docs/PANEL.md`) :
  * rangées = (date, actif) ; découpage par date (`make_split` sur les dates où >= `min_assets` actifs sont exploitables) ;
  * le rééchantillonnage par blocs utilise des blocs de `mean_block × (nombre d'actifs par date)` lignes : un bloc couvre
    ~`mean_block` DATES, car les actifs d'une même date sont fortement corrélés (le bootstrap ne les traite jamais comme indépendants) ;
  * la stratégie est un portefeuille à poids égaux entre les actifs disponibles ; un Sharpe unique, avec toutes les
    références (passif, tendance simple, liquidités), coûts de base / adverses / stress, DSR, PBO, puissance ;
  * critères propres au panel : IC en coupe transversale et « largeur » (le résultat ne repose pas sur 1-2 actifs) ;
  * pas de modèle de distribution des rendements (couverture, pinball) ni d'empilement dans cette version : voir `not_covered`.

L'absence de signal est une sortie normale. Un actif récent ou hors univers peut être SCORÉ par le modèle commun, mais il reste
« non validé sur cet actif ».
"""
from __future__ import annotations

import argparse
import functools
import html
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from . import __version__
from .backtest import apply_vol_target, block_stability, run_backtest
from .calibration import calibration_report, fit_calibrator, log_loss_vec
from .cost_models import NOT_COVERED, SCENARIOS, scenario_market
from .data import DataConnector, Dataset, _slice, data_fingerprint, load_dataset
from .feature_engineering import LabelSpec, make_features, make_labels, trailing_base_rate, valid_rows
from .labeling import PredictionContract
from .metrics import ASSUMPTIONS, equal_risk_comparison
from .protocol import COMPLEXITY, STATUSES, Prepared, _grid, _make_clf, _reference_nets, prepare, select_candidate
from .registry import to_jsonable
from .stats import (bootstrap_auc, bootstrap_mean_pvalue, bootstrap_sharpe, deflated_sharpe_both, effective_sample_size, minimum_detectable_auc,
                    minimum_detectable_sharpe, moments, paired_sharpe_test, prob_sharpe_ratio, probability_of_backtest_overfitting)
from .validation import (InsufficientDataError, LockedTest, LockedTestAlreadyOpened, ProtocolReuseError, TrialLedger, WalkForwardSpec, alpha_effective,
                         inner_splits, make_split, protocol_hash)

PANEL_CODE_VERSION = "0.1.0-panel-1"
PANEL_NOT_COVERED = [
    "modèle de distribution des rendements (couverture des quantiles, pinball) : absent de la version panel 0.1.0",
    "empilement (stacking) des modèles : seuls les modèles seuls et leur moyenne sont candidats",
    "corrélation entre actifs en période de stress : le portefeuille à poids égaux n'est pas optimisé",
    "capacité et impact de marché pour les petits actifs (coûts supposés identiques à ceux du marché)",
    "survie : les actifs retirés de la cote avant la date de téléchargement n'ont pas d'historique",
]


# ---------------------------------------------------------------------------
# Politique pré-enregistrée
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PanelPolicy:
    """Tous les seuils du protocole panel. Toute modification change l'empreinte du protocole (donc exige un nouveau test final)."""

    # découpage (en DATES)
    final_test_bars: int = 500
    n_folds: int = 5
    eval_len: int = 126
    cal_len: int = 250
    min_train: int = 750
    embargo: int = 0
    # univers
    min_assets: int = 3  # actifs exploitables minimum pour qu'une date compte
    min_asset_obs: int = 300  # observations exploitables minimum pour qu'un actif entre dans l'étude
    max_gap_share: float = 0.01  # part maximale de jours manquants (marchés continus)
    # candidats
    models: tuple = ("logit", "et", "gbm")
    use_ensembles: bool = True
    tune: bool = True
    et_estimators: int = 120
    calibration: str = "platt"
    # niveaux de test
    alpha: float = 0.05
    screen_alpha: float = 0.20
    # suffisance et puissance (en dates)
    min_dev_obs: int = 500
    min_test_obs: int = 250
    min_n_eff_test: int = 150
    max_plausible_sharpe: float = 1.0
    power: float = 0.80
    # critères du test final
    min_auc_edge: float = 0.01
    ece_max: float = 0.08
    dsr_min: float = 0.95
    min_positive_blocks: int = 3
    max_block_share: float = 0.60
    max_es_ratio: float = 1.5
    max_drawdown: float = 0.30
    max_looks: int = 12
    min_positive_asset_share: float = 0.50  # part des actifs dont la contribution nette est positive
    max_asset_share: float = 0.40  # part maximale du gain total portée par un seul actif (plancher : 2 / nombre d'actifs)
    # rééchantillonnage
    n_boot: int = 1000
    dev_boot: int = 300
    mean_block: int = 10  # EN DATES ; multiplié par le nombre d'actifs par date pour les lignes empilées
    seed: int = 0
    # exposition (par actif, puis poids égaux)
    edge_scale: float = 0.05  # écart de probabilité (modèle − fréquence connue) qui donne l'exposition maximale
    vol_target: float = 0.10
    max_leverage: float = 1.0

    def as_dict(self) -> dict:
        d = asdict(self)
        d["models"] = list(self.models)
        return d

    def spec(self) -> WalkForwardSpec:
        return WalkForwardSpec(self.n_folds, self.eval_len, self.cal_len, self.min_train, 2, self.embargo)

    @classmethod
    def fast(cls, **kw) -> "PanelPolicy":
        """Version allégée (tests, simulations) : mêmes critères, moins de modèles et de rééchantillonnages."""
        base = dict(models=("logit", "et"), tune=False, et_estimators=40, n_boot=300, dev_boot=150)
        base.update(kw)
        return cls(**base)


# ---------------------------------------------------------------------------
# Préparation du panel
# ---------------------------------------------------------------------------
@dataclass
class PanelPrepared:
    symbols: list
    index: pd.DatetimeIndex  # calendrier commun (union des dates)
    preps: dict  # symbole -> Prepared (barres propres à l'actif)
    pos: dict  # symbole -> positions de ses barres dans le calendrier commun
    contract: PredictionContract
    cols: list
    X: np.ndarray  # (A, T, F)
    y: np.ndarray  # (A, T) direction réalisée
    z: np.ndarray
    vol: np.ndarray
    bench: np.ndarray  # fréquence de hausse glissante connue (référence naïve)
    ok: np.ndarray  # variables exploitables
    usable: np.ndarray  # variables exploitables ET étiquette connue
    excluded: dict
    dropped_columns: list

    @property
    def n_dates(self) -> int:
        return self.y.shape[1]

    @property
    def n_assets(self) -> int:
        return len(self.symbols)


def build_panel(datasets: dict, contract: PredictionContract, policy: PanelPolicy) -> PanelPrepared:
    preps, excluded = {}, {}
    for sym, ds in datasets.items():
        q = getattr(ds, "quality", None)
        if q is not None and not getattr(q, "ok", True):
            excluded[sym] = f"qualité des données bloquante : {q.summary()}"
            continue
        bars = ds.bars
        if getattr(ds.market, "calendar", "") == "all_days" and len(bars) > 1:
            span = (bars.index[-1] - bars.index[0]).days + 1
            if len(bars) < (1.0 - policy.max_gap_share) * span:
                excluded[sym] = f"{span - len(bars)} jours manquants sur {span} (> {policy.max_gap_share:.0%}) : calendrier irrégulier"
                continue
        p = prepare(ds, contract)
        if int(p.usable.sum()) < policy.min_asset_obs:
            excluded[sym] = f"{int(p.usable.sum())} observations exploitables < minimum {policy.min_asset_obs} (historique trop court)"
            continue
        preps[sym] = p
    if len(preps) < policy.min_assets:
        raise InsufficientDataError(f"{len(preps)} actif(s) exploitable(s) < minimum {policy.min_assets}")
    symbols = sorted(preps)
    common = [c for c in preps[symbols[0]].cols if all(c in preps[s].cols for s in symbols)]
    dropped = sorted({c for s in symbols for c in preps[s].cols if c not in common})
    index = functools.reduce(lambda a, b: a.union(b), [preps[s].dataset.bars.index for s in symbols])
    A, T, F = len(symbols), len(index), len(common)
    X = np.full((A, T, F), np.nan)
    y, z, vol, bench = (np.full((A, T), np.nan) for _ in range(4))
    ok, usable = np.zeros((A, T), bool), np.zeros((A, T), bool)
    pos = {}
    for i, s in enumerate(symbols):
        p = preps[s]
        pi = index.get_indexer(p.dataset.bars.index)
        pos[s] = pi
        Xa = p.feats[common]
        if contract.feature_lag_bars:
            Xa = Xa.shift(contract.feature_lag_bars)
        v = p.vol
        ok_a = valid_rows(Xa) & np.isfinite(v) & (v > 0)
        lab = np.isfinite(p.y) & np.isfinite(p.z)
        X[i, pi], y[i, pi], z[i, pi], vol[i, pi], bench[i, pi] = Xa.to_numpy(float), p.y, p.z, v, p.bench
        ok[i, pi], usable[i, pi] = ok_a, ok_a & lab
    return PanelPrepared(symbols, index, preps, pos, contract, common, X, y, z, vol, bench, ok, usable, excluded, dropped)


def _pool(pp: PanelPrepared, rows, labelled: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Couples (actif, date) exploitables sur les dates `rows`, triés par date puis par actif."""
    rows = np.asarray(rows, dtype=int)
    m = (pp.usable if labelled else pp.ok)[:, rows]
    t_loc, a = np.nonzero(m.T)
    return a, rows[t_loc]


def _assets_per_date(t: np.ndarray) -> int:
    return int(max(1, round(len(t) / max(len(np.unique(t)), 1))))


# ---------------------------------------------------------------------------
# Apprentissage : un modèle commun
# ---------------------------------------------------------------------------
def _fit_pool(pp: PanelPrepared, kind: str, rows_tr, rows_ca, policy: PanelPolicy, seed: int) -> dict:
    """Réglage imbriqué PAR DATE → entraînement → calibration sur la fenêtre de calibration (jamais sur l'entraînement)."""
    grid, params, table = _grid(kind, policy), None, []
    params = grid[0]
    if len(grid) > 1:
        splits = inner_splits(rows_tr, pp.contract)
        if splits:
            for g in grid:
                ls = []
                for tr, va in splits:
                    a, t = _pool(pp, tr)
                    a2, t2 = _pool(pp, va)
                    est = _make_clf(kind, g, seed, policy).fit(pp.X[a, t], pp.y[a, t])
                    ls.append(float(log_loss_vec(est.predict_proba(pp.X[a2, t2])[:, 1], pp.y[a2, t2]).mean()))
                table.append({"params": g, "logloss": float(np.mean(ls))})
            params = min(table, key=lambda r: r["logloss"])["params"]
    a, t = _pool(pp, rows_tr)
    est = _make_clf(kind, params, seed, policy).fit(pp.X[a, t], pp.y[a, t])
    a2, t2 = _pool(pp, rows_ca)
    cal, warns = fit_calibrator(est.predict_proba(pp.X[a2, t2])[:, 1], pp.y[a2, t2], policy.calibration)
    return {"estimator": est, "calibrator": cal, "params": params, "tune": table, "warnings": warns, "n_train": int(len(a)), "n_cal": int(len(a2))}


def _predict(pp: PanelPrepared, fit: dict, rows, labelled: bool = True):
    a, t = _pool(pp, rows, labelled)
    return a, t, fit["calibrator"].predict(fit["estimator"].predict_proba(pp.X[a, t])[:, 1])


def run_development(pp: PanelPrepared, split, policy: PanelPolicy, seed: int) -> dict:
    kinds = list(policy.models)
    A, T = pp.y.shape
    p_cal = {k: np.full((A, T), np.nan) for k in kinds}
    fold_of, info = np.zeros(T, dtype=int), []
    for fold in split.folds:
        fold_of[fold.eval_rows] = fold.k
        row = {"k": fold.k, "n_dates_train": int(len(fold.train_rows)), "n_dates_cal": int(len(fold.cal_rows)), "n_dates_eval": int(len(fold.eval_rows)), "models": {}}
        for kind in kinds:
            fit = _fit_pool(pp, kind, fold.train_rows, fold.cal_rows, policy, seed)
            a, t, p = _predict(pp, fit, fold.eval_rows)
            p_cal[kind][a, t] = p
            row["models"][kind] = {"params": fit["params"], "tune": fit["tune"], "calibration": fit["calibrator"].describe(), "warnings": fit["warnings"],
                                   "n_train_rows": fit["n_train"]}
        info.append(row)
    return {"p_cal": p_cal, "fold_of": fold_of, "fold_info": info}


# ---------------------------------------------------------------------------
# Stratégie : exposition par actif, portefeuille à poids égaux
# ---------------------------------------------------------------------------
def _targets(pp: PanelPrepared, P: np.ndarray, policy: PanelPolicy) -> dict:
    """Position cible de chaque actif : signe et ampleur de (probabilité − fréquence connue), puis ciblage de volatilité."""
    out = {}
    for i, s in enumerate(pp.symbols):
        prep = pp.preps[s]
        bars, market = prep.dataset.bars, prep.dataset.market
        edge = np.nan_to_num(P[i, pp.pos[s]] - pp.bench[i, pp.pos[s]], nan=0.0)
        side = np.clip(edge / policy.edge_scale, -1.0, 1.0)
        if not market.allow_short:
            side = np.clip(side, 0.0, 1.0)
        tgt = pd.Series(side, index=bars.index)
        out[s] = apply_vol_target(tgt, pd.Series(prep.vol, index=bars.index), market.periods_per_year, policy.vol_target, policy.max_leverage)
    return out


def _portfolio(pp: PanelPrepared, tgts: dict, policy: PanelPolicy, scenario: str, t0, t1=None) -> dict:
    """Rendements nets du portefeuille à poids égaux entre les actifs disponibles à chaque date (coûts propres à chaque actif)."""
    nets, turn, expo = {}, [], []
    for s in pp.symbols:
        prep = pp.preps[s]
        bars, market = prep.dataset.bars, prep.dataset.market
        res = run_backtest(bars, tgts[s], scenario_market(market, scenario), prep.contract.label_spec().execution(), 1.0, policy.max_leverage)
        net = res.net[res.net.index >= t0]
        if t1 is not None:
            net = net[net.index < t1]
        nets[s] = net
        w = res.held[res.held.index >= t0]
        turn.append(float(res.turnover.reindex(w.index).mean() * market.periods_per_year))
        expo.append(float(w.abs().mean()))
    df = pd.DataFrame(nets).sort_index()
    return {"net": df.mean(axis=1, skipna=True).dropna(), "by_asset": df, "turnover_ann_mean": float(np.mean(turn)), "exposure_mean": float(np.mean(expo))}


def _series_metrics(net: pd.Series, ppy: int) -> dict:
    x = net.to_numpy(float)
    n = len(x)
    sd = float(x.std(ddof=1)) if n > 2 else 0.0
    eq = np.cumprod(1.0 + x) if n else np.array([1.0])
    return {"n_obs": int(n), "sharpe": float(x.mean() / sd * np.sqrt(ppy)) if sd > 1e-12 else 0.0, "ann_return": float(eq[-1] ** (ppy / max(n, 1)) - 1.0) if eq[-1] > 0 else float("nan"),
            "ann_vol": float(sd * np.sqrt(ppy)), "max_dd": float((eq / np.maximum.accumulate(eq) - 1.0).min()), "subperiods": block_stability(net, ppy, 4) if n >= 8 else {"n_positive": 0, "max_share": 1.0, "block_sharpes": []}}


# ---------------------------------------------------------------------------
# Évaluation des candidats en développement
# ---------------------------------------------------------------------------
def evaluate_candidates(pp: PanelPrepared, split, dev: dict, policy: PanelPolicy, seed: int) -> dict:
    kinds = list(policy.models)
    P = {k: dev["p_cal"][k] for k in kinds}
    if policy.use_ensembles and len(kinds) >= 2:
        P["avg"] = np.mean([dev["p_cal"][k] for k in kinds], axis=0)
    dates = np.flatnonzero(dev["fold_of"] > 0)
    a, t = _pool(pp, dates)
    y, b, k_per_date = pp.y[a, t], pp.bench[a, t], _assets_per_date(t)
    blk = policy.mean_block * k_per_date
    t0, t1 = pp.index[split.folds[0].eval_start], pp.index[min(split.t_lock, len(pp.index) - 1)]
    ppy = pp.preps[pp.symbols[0]].dataset.market.periods_per_year
    out, nets = {}, {}
    for c, Pc in P.items():
        p = Pc[a, t]
        d_t = pd.Series(log_loss_vec(p, y) - log_loss_vec(b, y)).groupby(t).mean().to_numpy()  # moyenne en coupe transversale par date
        n_eff = effective_sample_size(d_t)
        gain, se = float(-d_t.mean()), float(d_t.std(ddof=1) / np.sqrt(max(n_eff, 2.0)))
        cal = calibration_report(p, y, b, n_boot=policy.dev_boot, mean_block=blk, seed=seed, slope_boot=policy.dev_boot)
        auc = bootstrap_auc(p, y, policy.dev_boot, blk, seed)
        port = _portfolio(pp, _targets(pp, Pc, policy), policy, "base", t0, t1)
        net = port["net"]
        sd = float(net.std(ddof=1)) if len(net) > 2 else 0.0
        sr_bar = float(net.mean() / sd) if sd > 1e-12 else 0.0
        nets[c] = net
        out[c] = {"n": int(len(a)), "n_dates": int(len(np.unique(t))), "assets_per_date": k_per_date, "gain_logloss": gain, "gain_se": se, "auc": auc["auc"], "auc_p": auc["p_value"],
                  "calibration": cal, "net_sharpe": float(sr_bar * np.sqrt(ppy)), "sr_bar": sr_bar, "n_net": int(len(net)),
                  "n_eff_net": effective_sample_size(net) if len(net) > 10 else float(len(net)), "complexity": COMPLEXITY.get(c, 9)}
    return {"candidates": out, "n_dates": int(len(np.unique(t))), "nets": nets}


# ---------------------------------------------------------------------------
# Test final
# ---------------------------------------------------------------------------
def _daily_ic(edge: np.ndarray, z: np.ndarray, usable: np.ndarray, dates, min_assets: int) -> np.ndarray:
    out = []
    for t in dates:
        m = usable[:, t] & np.isfinite(edge[:, t])
        if m.sum() < min_assets:
            continue
        e, r = rankdata(edge[m, t]), rankdata(z[m, t])
        if e.std() < 1e-12 or r.std() < 1e-12:
            continue
        out.append(float(np.corrcoef(e, r)[0, 1]))
    return np.asarray(out)


def _criterion(cid: str, label: str, passed: bool, value, threshold, detail: str = "") -> dict:
    return {"id": cid, "label": label, "passed": bool(passed), "value": value, "threshold": threshold, "detail": detail}


def _train_final(pp: PanelPrepared, split, policy: PanelPolicy, seed: int, chosen: str, kinds: list, phash: str) -> dict:
    """Entraîne, calibre et fige le candidat retenu AVANT le test final (aucune donnée du test final n'y entre)."""
    fin = split.final
    members = list(kinds) if chosen == "avg" else [chosen]
    fits = {k: _fit_pool(pp, k, fin.train_rows, fin.cal_rows, policy, seed) for k in members}
    A, T = pp.y.shape
    Pf = np.full((A, T), np.nan)
    dates = np.arange(split.t_lock, T)
    parts = [_predict(pp, fits[k], dates, labelled=False) for k in members]
    a, t = parts[0][0], parts[0][1]
    Pf[a, t] = np.mean([q[2] for q in parts], axis=0)
    a_tr, t_tr = _pool(pp, fin.train_rows)
    c = pp.contract
    bundle = {
        "schema_version": "panel-1", "kind": "panel_bundle", "contract": c.as_dict(), "contract_hash": c.hash(), "protocol_hash": phash,
        "label": {"horizon": c.horizon, "delay_bars": c.delay_bars, "exec_price": c.exec_price}, "feature_columns": pp.cols, "feature_lag_bars": c.feature_lag_bars,
        "members": {k: {"estimator": v["estimator"], "calibrator": v["calibrator"], "params": v["params"]} for k, v in fits.items()},
        "weights": [1.0 / len(members)] * len(members), "base_rate": float(pp.y[a_tr, t_tr].mean()),
        "decision": {"edge_scale": policy.edge_scale, "vol_target": policy.vol_target, "max_leverage": policy.max_leverage},
        "train": {"market": pp.preps[pp.symbols[0]].dataset.market.name, "universe": list(pp.symbols), "n_rows": int(len(a_tr)), "n_dates": int(len(fin.train_rows)),
                  "train_start": pd.Timestamp(pp.index[fin.train_rows[0]]).isoformat(), "cutoff": pd.Timestamp(pp.index[split.t_lock - 1]).isoformat(),
                  "package_version": __version__, "code_version": PANEL_CODE_VERSION},
    }
    return {"bundle": bundle, "Pf": Pf, "fits": fits}


def _reference_portfolio(pp: PanelPrepared, t0, policy: PanelPolicy) -> dict:
    per = {s: _reference_nets(pp.preps[s], t0, policy) for s in pp.symbols}
    return {name: pd.DataFrame({s: per[s][name]["net"] for s in pp.symbols}).mean(axis=1, skipna=True).dropna() for name in ("passif", "cash", "regle_simple")}


def _evaluate_final(pp: PanelPrepared, split, policy: PanelPolicy, seed: int, Pf: np.ndarray, refs: dict, alpha_eff: float, trials: list,
                    n_overlap: int, dev_ok: bool) -> dict:
    ppy = pp.preps[pp.symbols[0]].dataset.market.periods_per_year
    t0 = pp.index[split.t_lock]
    tgts = _targets(pp, Pf, policy)
    port = {sc: _portfolio(pp, tgts, policy, sc, t0) for sc in ("base", "adverse", "stress")}
    nets = {sc: v["net"] for sc, v in port.items()}
    mets = {sc: _series_metrics(v, ppy) for sc, v in nets.items()}
    hold = nets["base"]
    n_obs = int(len(hold))
    sd = float(hold.std(ddof=1)) if n_obs > 2 else 0.0
    sr_bar = float(hold.mean() / sd) if sd > 1e-12 else 0.0
    skew_, kurt_ = moments(hold) if n_obs > 3 else (0.0, 3.0)
    n_eff = effective_sample_size(hold) if n_obs > 10 else float(n_obs)
    bs = bootstrap_sharpe(hold.to_numpy(), ppy, policy.n_boot, policy.mean_block, seed)
    vs_pass = paired_sharpe_test(hold.to_numpy(), refs["passif"].reindex(hold.index).fillna(0.0).to_numpy(), ppy, policy.n_boot, policy.mean_block, seed)
    vs_rule = paired_sharpe_test(hold.to_numpy(), refs["regle_simple"].reindex(hold.index).fillna(0.0).to_numpy(), ppy, policy.n_boot, policy.mean_block, seed)
    eq = equal_risk_comparison(hold, refs["passif"], ppy)
    dsr = deflated_sharpe_both(sr_bar, max(n_eff, 3.0), skew_, kurt_, trials, len(trials))
    psr = float(prob_sharpe_ratio(sr_bar, 0.0, max(n_eff, 3.0), skew_, kurt_))

    dates = np.arange(split.t_lock, pp.n_dates)
    a, t = _pool(pp, dates)
    p, y, b, blk = Pf[a, t], pp.y[a, t], pp.bench[a, t], policy.mean_block * _assets_per_date(t)
    cal = calibration_report(p, y, b, n_boot=policy.n_boot, mean_block=blk, seed=seed)
    auc = bootstrap_auc(p, y, policy.n_boot, blk, seed)
    ic = _daily_ic(Pf - pp.bench, pp.z, pp.usable, dates, policy.min_assets)
    ic_test = bootstrap_mean_pvalue(ic, "greater", policy.n_boot, policy.mean_block, seed) if len(ic) >= 30 else {"mean": float(ic.mean()) if len(ic) else float("nan"), "p_value": 1.0, "n": int(len(ic))}
    n_dates_test = int(len(np.unique(t)))
    d_t = pd.Series(log_loss_vec(p, y) - log_loss_vec(b, y)).groupby(t).mean().to_numpy()
    n_eff_dates = effective_sample_size(d_t) if len(d_t) > 10 else float(len(d_t))
    mde_s = minimum_detectable_sharpe(n_eff, ppy, alpha_eff, policy.power)
    mde_a = minimum_detectable_auc(max(len(p), 10) * (n_eff_dates / max(n_dates_test, 1)), float(np.nanmean(y)) if len(y) else 0.5, alpha_eff, policy.power)

    by = port["base"]["by_asset"]
    contrib = by.sum(skipna=True)
    total = float(contrib.sum())
    pos_share = float((contrib > 0).mean())
    top_share = float(contrib.max() / total) if total > 0 else 1.0
    cap = max(policy.max_asset_share, 2.0 / max(len(contrib), 1))
    per_asset = []
    for i, s in enumerate(pp.symbols):
        col = by[s].dropna()
        m = pp.usable[i, split.t_lock:]
        pa_auc = float("nan")
        if m.sum() >= 60 and len(np.unique(pp.y[i, split.t_lock:][m])) == 2:
            from .calibration import roc_auc
            pa_auc = float(roc_auc(Pf[i, split.t_lock:][m], pp.y[i, split.t_lock:][m]))
        per_asset.append({"symbol": s, "n_obs": int(len(col)), "net_contribution": float(col.sum()) if len(col) else None, "auc": pa_auc,
                          "net_sharpe": _series_metrics(col, ppy)["sharpe"] if len(col) > 30 else None})
    es_s, es_p = eq["strategy"]["es_5pct"], eq["passive_equal_vol"]["es_5pct"]
    es_ratio = float(es_s / es_p) if es_p is not None and es_p < -1e-12 and es_s is not None else 0.0
    blocks = mets["base"]["subperiods"]
    sh = {k: float(v["sharpe"]) for k, v in mets.items()}
    ece, slope = cal["calibration"]["ece"], cal["calibration"]["slope"]["slope"]
    crit = [
        _criterion("data_sufficient", "Assez de dates pour conclure", dev_ok and n_dates_test >= policy.min_test_obs and n_eff >= policy.min_n_eff_test,
                   {"n_test": n_dates_test, "n_dates_test": n_dates_test, "n_rows_test": int(len(a)), "n_eff": round(n_eff, 1)}, {"min_test_obs": policy.min_test_obs, "min_n_eff": policy.min_n_eff_test}),
        _criterion("discrimination", "Discrimination (lignes empilées, blocs par date) : AUC au-dessus du hasard, significative", auc["p_value"] < alpha_eff and auc["auc"] >= 0.5 + policy.min_auc_edge,
                   {"auc": auc["auc"], "p": auc["p_value"]}, {"alpha": alpha_eff, "auc_min": 0.5 + policy.min_auc_edge}),
        _criterion("calibration", "Calibration : pas pire que la fréquence connue, ECE bornée, pente positive",
                   cal["calibration"]["p_worse"] >= policy.alpha and np.isfinite(ece) and ece <= policy.ece_max and np.isfinite(slope) and slope > 0,
                   {"p_worse": cal["calibration"]["p_worse"], "ece": ece, "slope": slope}, {"p_worse_min": policy.alpha, "ece_max": policy.ece_max, "slope_min": 0.0}),
        _criterion("cross_section_ic", "Classement en coupe transversale : IC moyen positif et significatif",
                   bool(ic_test["mean"] > 0 and ic_test["p_value"] < alpha_eff), {"ic_mean": ic_test["mean"], "p": ic_test["p_value"], "n_dates": ic_test["n"]}, {"alpha": alpha_eff}),
        _criterion("net_sharpe", "Sharpe net du portefeuille (coûts de base) > 0 et significatif", bs["sharpe"] > 0 and bs["p_value"] < alpha_eff,
                   {"sharpe": bs["sharpe"], "p": bs["p_value"], "ci": [bs["ci_low"], bs["ci_high"]]}, {"alpha": alpha_eff}),
        _criterion("dsr", "Sharpe déflaté (nombre d'essais journalisé) ≥ seuil", dsr["dsr"] >= policy.dsr_min,
                   {"dsr": dsr["dsr"], "retenu": dsr["retenu"], "n_trials": dsr["n_trials"]}, {"dsr_min": policy.dsr_min}),
        _criterion("beats_passive", "Surpasse le passif équipondéré (test apparié)", vs_pass["p_value"] < alpha_eff, {"p": vs_pass["p_value"], "diff_sharpe": vs_pass["diff"]}, {"alpha": alpha_eff}),
        _criterion("beats_rule", "Surpasse la règle de tendance simple (test apparié)", vs_rule["p_value"] < alpha_eff, {"p": vs_rule["p_value"], "diff_sharpe": vs_rule["diff"]}, {"alpha": alpha_eff}),
        _criterion("adverse_costs", "Sharpe net > 0 avec des coûts défavorables", sh["adverse"] > 0, {"adverse": sh["adverse"], "stress": sh["stress"]}, {"min": 0.0},
                   "le scénario stress est rapporté mais n'est pas bloquant"),
        _criterion("tail_risk", "Risque de queue : ES 5 % et drawdown dans les limites", es_ratio <= policy.max_es_ratio and mets["base"]["max_dd"] >= -policy.max_drawdown,
                   {"es_ratio_vs_passive_equal_vol": es_ratio, "max_dd": mets["base"]["max_dd"]}, {"max_es_ratio": policy.max_es_ratio, "max_drawdown": policy.max_drawdown}),
        _criterion("stability", "Résultat non concentré sur un seul épisode", blocks["n_positive"] >= policy.min_positive_blocks and blocks["max_share"] <= policy.max_block_share,
                   {"n_positive": blocks["n_positive"], "max_share": blocks["max_share"]}, {"min_positive": policy.min_positive_blocks, "max_share": policy.max_block_share}),
        _criterion("breadth", "Largeur : le gain ne repose pas sur un ou deux actifs", pos_share >= policy.min_positive_asset_share and top_share <= cap,
                   {"positive_asset_share": pos_share, "top_asset_share": top_share, "n_assets": int(len(contrib))}, {"min_positive_asset_share": policy.min_positive_asset_share, "max_asset_share": cap}),
        _criterion("looks", "Fenêtre finale non épuisée par des consultations répétées", n_overlap + 1 <= policy.max_looks, {"looks": n_overlap + 1}, {"max_looks": policy.max_looks}),
    ]
    k = float(norm.ppf(1 - alpha_eff) + norm.ppf(policy.power))
    power = {"mde_sharpe_annual": mde_s, "max_plausible_sharpe": policy.max_plausible_sharpe, "adequate": bool(mde_s <= policy.max_plausible_sharpe), "alpha": alpha_eff, "power": policy.power,
             "bars_needed_for_plausible_sharpe": int(np.ceil(k ** 2 * ppy / policy.max_plausible_sharpe ** 2 * (n_obs / max(n_eff, 1.0))))}
    return {"criteria": crit, "passed": bool(all(c["passed"] for c in crit)), "failed": [c["id"] for c in crit if not c["passed"]], "n_obs": n_obs, "n_eff": n_eff, "sr_bar": sr_bar,
            "sharpe": bs, "psr_vs_zero": psr, "dsr": dsr, "metrics": mets, "equal_risk": eq, "discrimination": {**auc, "mde_auc": mde_a}, "calibration": cal,
            "cross_section_ic": ic_test, "vs_passive": vs_pass, "vs_rule": vs_rule, "power": power, "per_asset": per_asset,
            "turnover_ann_mean": port["base"]["turnover_ann_mean"], "exposure_mean": port["base"]["exposure_mean"],
            "references": {k_: _series_metrics(v, ppy) for k_, v in refs.items()}, "nets": nets}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
@dataclass
class PanelResult:
    status: str
    report: dict
    bundle: dict | None = None
    predictions: pd.DataFrame | None = None
    ledger: TrialLedger | None = field(default=None, repr=False)

    @property
    def promoted(self) -> bool:
        return self.status == "PROMOTE"


def _result(status: str, report: dict, **kw) -> PanelResult:
    if status not in STATUSES:
        raise ValueError(status)
    report["status"] = status
    return PanelResult(status, report, **kw)


def _ts(index, pos) -> str:
    return pd.Timestamp(index[min(max(int(pos), 0), len(index) - 1)]).isoformat()


def run_panel(datasets: dict, contract: PredictionContract | None = None, policy: PanelPolicy | None = None, ledger: TrialLedger | None = None,
              study: str | None = None, reproduction: bool = False) -> PanelResult:
    """Exécute le protocole panel sur `datasets` ({symbole: Dataset}, un seul marché) et retourne la décision et le rapport."""
    t_start = time.time()
    policy = policy or PanelPolicy()
    ledger = ledger or TrialLedger()
    market_name = next(iter(datasets.values())).market.name
    contract = contract or PredictionContract(market_name, "", horizon=1)
    study = study or f"panel:{contract.family}"
    seed, kinds = policy.seed, list(policy.models)
    phash = protocol_hash(contract, policy.as_dict(), PANEL_CODE_VERSION)
    ledger.register_protocol(phash, contract.hash(), {"contract": contract.as_dict(), "policy": policy.as_dict(), "code": PANEL_CODE_VERSION, "registered_before_final_test": True})
    report: dict = {"package_version": __version__, "panel_code_version": PANEL_CODE_VERSION, "protocol_hash": phash, "reproduction": bool(reproduction), "contract": contract.as_dict(),
                    "contract_hash": contract.hash(), "contract_description": contract.describe(), "policy": policy.as_dict(), "study": study, "market": market_name,
                    "assumptions": ASSUMPTIONS, "not_covered": list(NOT_COVERED) + PANEL_NOT_COVERED, "cost_scenarios": {k: v.description for k, v in SCENARIOS.items()}, "warnings": []}

    def idle(reason: str, code: str) -> PanelResult:
        report.update(reasons=[code], explanation=reason, seconds=round(time.time() - t_start, 2))
        return _result("INSUFFICIENT_EVIDENCE", report, ledger=ledger)

    try:
        pp = build_panel(datasets, contract, policy)
    except InsufficientDataError as exc:
        report["universe"] = {"requested": sorted(datasets)}
        return idle(str(exc), "INSUFFICIENT_ASSETS")
    A, T = pp.y.shape
    report["universe"] = {"requested": sorted(datasets), "used": list(pp.symbols), "excluded": pp.excluded, "dropped_columns": pp.dropped_columns,
                          "feature_columns": pp.cols, "assets_per_date_median": float(np.median(pp.usable.sum(0)[pp.usable.sum(0) > 0])),
                          "start": _ts(pp.index, 0), "end": _ts(pp.index, T - 1),
                          "fingerprint": "|".join(f"{s}:{data_fingerprint(pp.preps[s].dataset.bars)[:8]}" for s in pp.symbols)[:400]}
    if pp.dropped_columns:
        report["warnings"].append(f"variables absentes de certains actifs, retirées pour tous : {pp.dropped_columns}")
    valid_dates = pp.usable.sum(0) >= policy.min_assets
    try:
        split = make_split(valid_dates, contract, policy.spec(), policy.final_test_bars)
    except InsufficientDataError as exc:
        return idle(str(exc), "INSUFFICIENT_DATA_FOR_SPLIT")
    report["split"] = split.summary(pp.index)

    # -- développement -------------------------------------------------------------------------------
    t1 = time.time()
    dev = run_development(pp, split, policy, seed)
    ev = evaluate_candidates(pp, split, dev, policy, seed)
    cands, dev_n = ev["candidates"], ev["n_dates"]
    sel = select_candidate(cands, kinds, policy, None)
    nets_df = pd.concat(ev["nets"], axis=1).dropna() if len(ev["nets"]) > 1 else None
    pbo = probability_of_backtest_overfitting(nets_df.to_numpy(), 10) if nets_df is not None and len(nets_df) >= 200 else {"pbo": float("nan"), "note": "trop peu d'essais ou d'observations"}
    inst = f"panel:{market_name}"
    for c, m in cands.items():
        ledger.record_trial(study, inst, phash, "candidate", c, config={"members": kinds if c == "avg" else [c], "n_assets": A}, windows={"dev": report["split"]["dev"]}, seed=seed,
                            metrics={"sr_bar": m["sr_bar"], "net_sharpe": m["net_sharpe"], "gain_logloss": m["gain_logloss"], "auc": m["auc"]},
                            status="kept" if c == sel["chosen"] else "rejected", reason="" if c == sel["chosen"] else "non retenu par la règle de sélection (développement)")
    trials = ledger.sharpe_trials(study)
    report["development"] = {"n_dates_oof": int(dev_n), "folds": dev["fold_info"], "candidates": cands, "selection": sel, "pbo": pbo, "trials_logged": int(len(trials)), "seconds": round(time.time() - t1, 2)}
    dev_ok, chosen = dev_n >= policy.min_dev_obs, sel["chosen"]
    ppy = pp.preps[pp.symbols[0]].dataset.market.periods_per_year

    if not dev_ok:
        report["final_opened"] = False
        return idle(f"{dev_n} dates hors pli < minimum {policy.min_dev_obs} : développement trop court pour conclure", "DEV_TOO_SHORT")
    if not sel["promising"]:
        report["final_opened"] = False
        mde = minimum_detectable_sharpe(cands[chosen]["n_eff_net"], ppy, policy.alpha, policy.power)
        report["power_dev"] = {"mde_sharpe_annual": mde, "max_plausible_sharpe": policy.max_plausible_sharpe}
        adequate = mde <= policy.max_plausible_sharpe
        report["reasons"] = ["NO_PROMISING_CANDIDATE_IN_DEVELOPMENT"] + ([] if adequate else ["LOW_POWER"])
        report["explanation"] = ("Aucun candidat ne classe la direction mieux que le hasard en développement : le test final n'a pas été ouvert (il reste disponible). " +
                                 ("Le développement avait la puissance de détecter un avantage plausible : aucun avantage démontré." if adequate
                                  else "Mais le développement est trop court pour détecter un avantage plausible : absence de preuve, pas preuve d'absence."))
        report["seconds"] = round(time.time() - t_start, 2)
        return _result("NO_CHAMPION" if adequate else "INSUFFICIENT_EVIDENCE", report, ledger=ledger)

    # -- test final verrouillé : la clé de verrou ne dépend PAS de l'univers (ajouter un actif ne rouvre pas le test) ----
    f_start, f_end = _ts(pp.index, split.t_lock), _ts(pp.index, T - 1)
    lock = LockedTest(ledger, inst, contract.hash(), phash, f_start, f_end)
    try:
        opened = lock.open("décision", reproduction=reproduction)
    except (LockedTestAlreadyOpened, ProtocolReuseError) as exc:
        report["final_opened"] = False
        report["blocked"] = type(exc).__name__
        return idle(str(exc), "LOCKED_TEST_BLOCKED")
    n_overlap = int(opened["n_overlap"])
    alpha_eff = alpha_effective(policy.alpha, n_overlap)
    t2 = time.time()
    fin = _train_final(pp, split, policy, seed, chosen, kinds, phash)
    refs = _reference_portfolio(pp, pp.index[split.t_lock], policy)
    evalc = _evaluate_final(pp, split, policy, seed, fin["Pf"], refs, alpha_eff, trials, n_overlap, dev_ok)
    ledger.record_trial(study, inst, phash, "final_test", chosen, config={"window": [f_start, f_end], "n_overlap": n_overlap}, seed=seed,
                        metrics={"sr_bar": evalc["sr_bar"], "sharpe": evalc["sharpe"]["sharpe"], "p": evalc["sharpe"]["p_value"], "passed": evalc["passed"]},
                        status="kept" if evalc["passed"] else "rejected", reason=",".join(evalc["failed"]))
    power_ok = evalc["power"]["adequate"]
    reasons = []
    if evalc["passed"]:
        status = "PROMOTE"
        reasons.append("ALL_CRITERIA_PASSED")
    else:
        status = "NO_CHAMPION" if power_ok else "INSUFFICIENT_EVIDENCE"
        reasons.append("CANDIDATE_FAILED:" + ",".join(evalc["failed"]))
        if not power_ok:
            reasons.append("LOW_POWER")
    explanation = {"PROMOTE": "Tous les critères préétablis sont satisfaits sur un test final jamais consulté.",
                   "NO_CHAMPION": "Test final de puissance suffisante : aucun avantage démontré. Aucun modèle n'est déployé.",
                   "INSUFFICIENT_EVIDENCE": ("Test final trop court pour détecter un avantage plausible (Sharpe minimal détectable "
                                             f"{evalc['power']['mde_sharpe_annual']:.2f} > {policy.max_plausible_sharpe:.2f}) : absence de preuve, pas preuve d'absence.")}[status]
    report["final_opened"] = True
    report["final"] = {k: v for k, v in evalc.items() if k != "nets"} | {"window": [f_start, f_end], "n_overlap_prior_looks": n_overlap, "alpha_effective": alpha_eff, "chosen": chosen,
                                                                           "seconds": round(time.time() - t2, 2)}
    report["multiplicity"] = {"trials_logged": int(len(ledger.sharpe_trials(study))), "prior_overlapping_looks": n_overlap, "alpha": policy.alpha, "alpha_effective": alpha_eff,
                              "correction": "Bonferroni sur les consultations chevauchantes"}
    report["reasons"], report["explanation"], report["seconds"] = reasons, explanation, round(time.time() - t_start, 2)
    dates = np.arange(split.t_lock, T)
    a, t = _pool(pp, dates, labelled=False)
    pred = pd.DataFrame({"symbol": np.array(pp.symbols)[a], "date": pp.index[t], "p_up_calibrated": fin["Pf"][a, t], "base_rate_known": pp.bench[a, t]})
    return _result(status, report, bundle=fin["bundle"], predictions=pred, ledger=ledger)


# ---------------------------------------------------------------------------
# Déploiement : scorer N'IMPORTE QUEL actif avec le modèle commun
# ---------------------------------------------------------------------------
def score_panel_bundle(bundle: dict, bars: pd.DataFrame, market) -> pd.DataFrame:
    """Probabilité calibrée, exposition cible et variables de suivi pour un actif (validé ou non) : le modèle ne dépend d'aucune identité d'actif.

    Un actif absent de `bundle['train']['universe']` est « non validé sur cet actif » : la sortie porte `validated_on_symbol=False`.
    """
    feats = make_features(bars, market)
    cols = bundle["feature_columns"]
    X = feats[cols]
    if bundle["feature_lag_bars"]:
        X = X.shift(bundle["feature_lag_bars"])
    vol = feats["vol_ewma"]
    ok = valid_rows(X) & vol.notna().to_numpy() & (vol.to_numpy(float) > 0)
    p = np.full(len(bars), np.nan)
    if ok.any():
        ps = [m["calibrator"].predict(m["estimator"].predict_proba(X.to_numpy(float)[ok])[:, 1]) for m in bundle["members"].values()]
        p[ok] = np.average(ps, axis=0, weights=bundle["weights"])
    spec = LabelSpec(**bundle["label"])
    lab = make_labels(bars, spec, vol)
    bench = trailing_base_rate(lab["up"], spec, bundle["base_rate"]).to_numpy(float)
    d = bundle["decision"]
    edge = np.nan_to_num(p - bench, nan=0.0)
    side = np.clip(edge / d["edge_scale"], -1.0, 1.0)
    if not market.allow_short:
        side = np.clip(side, 0.0, 1.0)
    tgt = apply_vol_target(pd.Series(side, index=bars.index), vol, market.periods_per_year, d["vol_target"], d["max_leverage"])
    return pd.DataFrame({"p_up_calibrated": p, "base_rate_known": bench, "edge": p - bench, "target": tgt}, index=bars.index)


# ---------------------------------------------------------------------------
# Chargement de l'univers, rapport et ligne de commande
# ---------------------------------------------------------------------------

STABLECOIN_BASES = ("TUSD", "USDC", "FDUSD", "USDP", "BUSD", "USDT", "DAI", "EUR", "AEUR", "USD1", "PAXG")  # bases dont le prix ne bouge pas (ou n'est pas une crypto)


class BinanceKlinesConnector(DataConnector):
    """Lit les fichiers `<SYMBOLE>_1d_<AAAAMMJJ>.csv` écrits par le téléchargeur de l'interface (format klines Binance, sans en-tête).

    S'il y a plusieurs fichiers pour un symbole, le plus récent (date de fin la plus tardive) est utilisé.
    """

    def __init__(self, directory):
        self.directory = Path(directory)

    @staticmethod
    def symbol_of(path: Path) -> str:
        return path.stem.split("_1d_")[0]

    def symbols(self) -> list[str]:
        return sorted({self.symbol_of(p) for p in self.directory.glob("*_1d_*.csv")})

    def fetch(self, symbol, start=None, end=None):
        from .real_data.formats import parse_binance_klines
        files = sorted(self.directory.glob(f"{symbol}_1d_*.csv"))
        if not files:
            raise FileNotFoundError(f"aucun fichier {symbol}_1d_*.csv dans {self.directory}")
        df, _ = parse_binance_klines(files[-1])
        return _slice(df, start, end)


def is_stablecoin(symbol: str) -> bool:
    return any(symbol == f"{b}USDT" or symbol == f"{b}USDC" for b in STABLECOIN_BASES)

def load_universe(connector, market, symbols, start=None, end=None, strict: bool = True) -> tuple[dict, dict]:
    """Charge chaque symbole ; retourne ({symbole: Dataset}, {symbole: raison de l'échec})."""
    ok, failed = {}, {}
    for s in symbols:
        try:
            ok[s] = load_dataset(connector, market, s, start, end, strict=strict)
        except Exception as exc:  # une coin illisible n'arrête pas l'étude : elle est listée avec sa raison
            failed[s] = f"{type(exc).__name__}: {exc}"
    return ok, failed


def write_report(res: PanelResult, directory) -> dict:
    """Écrit les rapports du panel. `validation_summary.json` et `training_report.json` ont la structure lue par l'interface (page Entraînement) ;
    `panel_report.json` est le rapport complet et `panel_report.html` une version lisible."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    rep = res.report
    fin = dict(rep.get("final") or {})
    if isinstance(fin.get("calibration"), dict) and "calibration" in fin["calibration"]:
        fin["calibration"] = fin["calibration"]["calibration"]  # même forme que le rapport mono-actif
    universe = rep.get("universe", {})
    summary = {"status": res.status, "reasons": rep.get("reasons"), "explanation": rep.get("explanation"), "final_test_opened": bool(rep.get("final_opened")),
               "protocol_hash": rep.get("protocol_hash"), "contract_hash": rep.get("contract_hash"), "family": rep.get("study"), "package_version": rep.get("package_version"),
               "panel_code_version": rep.get("panel_code_version"), "not_covered": rep.get("not_covered"), "criteria": fin.get("criteria") or [],
               "universe": {"used": universe.get("used"), "excluded": universe.get("excluded"), "start": universe.get("start"), "end": universe.get("end")},
               "final": {k: fin[k] for k in ("window", "sharpe", "dsr", "power", "discrimination", "calibration", "metrics", "per_asset", "chosen", "alpha_effective") if k in fin} or None}
    training = {"development": rep.get("development"), "universe": universe, "split": rep.get("split"), "power_dev": rep.get("power_dev")}
    for name, obj in (("panel_report.json", rep), ("validation_summary.json", summary), ("training_report.json", training)):
        (d / name).write_text(json.dumps(to_jsonable(obj), ensure_ascii=False, indent=1), encoding="utf-8")
    rows = "".join(f"<tr><td>{html.escape(c['label'])}</td><td>{'oui' if c['passed'] else 'non'}</td><td><code>{html.escape(json.dumps(to_jsonable(c['value']), ensure_ascii=False))}</code></td></tr>"
                   for c in fin.get("criteria", []))
    assets = "".join(f"<tr><td>{html.escape(a['symbol'])}</td><td>{a['n_obs']}</td><td>{a['net_contribution'] if a['net_contribution'] is None else round(a['net_contribution'], 4)}</td>"
                     f"<td>{'' if a['auc'] != a['auc'] else round(a['auc'], 3)}</td></tr>" for a in fin.get("per_asset", []))
    excl = "".join(f"<li><b>{html.escape(k)}</b> : {html.escape(v)}</li>" for k, v in universe.get("excluded", {}).items())
    page = (f"<!doctype html><meta charset='utf-8'><title>Rapport panel</title><h1>Rapport panel — {html.escape(res.status)}</h1><p>{html.escape(rep.get('explanation', ''))}</p>"
            f"<h2>Critères du test final</h2><table border=1 cellpadding=4><tr><th>Critère</th><th>Réussi</th><th>Valeurs</th></tr>{rows}</table>"
            f"<h2>Par actif (test final)</h2><table border=1 cellpadding=4><tr><th>Actif</th><th>Obs.</th><th>Contribution nette</th><th>AUC</th></tr>{assets}</table>"
            f"<h2>Actifs utilisés</h2><p>{html.escape(', '.join(universe.get('used') or []))}</p><h2>Actifs exclus</h2><ul>{excl}</ul>"
            f"<h2>Non couvert</h2><ul>{''.join('<li>' + html.escape(x) + '</li>' for x in rep['not_covered'])}</ul>")
    (d / "panel_report.html").write_text(page, encoding="utf-8")
    return {"json": str(d / "panel_report.json"), "summary": str(d / "validation_summary.json"), "training": str(d / "training_report.json"), "html": str(d / "panel_report.html")}


def main(argv=None) -> int:
    from .data import CSVConnector
    from .markets import get_market

    ap = argparse.ArgumentParser(description="Étude multi-actifs : un modèle commun pour tous les actifs d'un marché")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--csv-dir", help="dossier contenant <SYMBOLE>.csv (colonnes date, open, high, low, close, volume)")
    g.add_argument("--binance-dir", help="dossier des fichiers <SYMBOLE>_1d_<AAAAMMJJ>.csv téléchargés par l'interface (format klines)")
    ap.add_argument("--market", default="crypto")
    ap.add_argument("--symbols", nargs="*", help="par défaut : tous les .csv du dossier")
    ap.add_argument("--exclude", nargs="*", default=[], help="symboles à écarter (ex. stablecoins)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ledger", default=None, help="fichier sqlite du journal des essais et des consultations du test final (défaut : <out>/ledger.sqlite). "
                                                   "Gardez le même fichier d'une exécution à l'autre : sans lui, le verrou du test final n'a aucune mémoire.")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--final-bars", type=int, default=500)
    a = ap.parse_args(argv)
    con = BinanceKlinesConnector(a.binance_dir) if a.binance_dir else CSVConnector(a.csv_dir)
    syms = a.symbols or (con.symbols() if a.binance_dir else sorted(p.stem for p in Path(a.csv_dir).glob("*.csv")))
    skipped = {s: "écarté : stablecoin (prix sans dynamique de marché)" for s in syms if a.market == "crypto" and is_stablecoin(s)}
    syms = [s for s in syms if s not in set(a.exclude) and s not in skipped]
    market = get_market(a.market)
    datasets, failed = load_universe(con, market, syms)
    failed.update(skipped)
    policy = (PanelPolicy.fast if a.fast else PanelPolicy)(final_test_bars=a.final_bars)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with TrialLedger(a.ledger or str(Path(a.out) / "ledger.sqlite")) as led:
        res = run_panel(datasets, None, policy, led)
    res.report.setdefault("universe", {}).setdefault("excluded", {}).update(failed)
    paths = write_report(res, a.out)
    print(f"{res.status} : {res.report.get('explanation')}\n{paths['html']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
