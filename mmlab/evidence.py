"""Preuves statistiques d'un panel d'actifs.

PRINCIPE CENTRAL : les observations indépendantes sont les DATES, pas les lignes (actif, date). Le 12 mars, presque toutes les cryptos
ont baissé ensemble : 100 lignes ce jour-là valent bien moins que 100 jours différents. Toutes les incertitudes ci-dessous sont donc
calculées par rééchantillonnage de BLOCS DE DATES (bootstrap stationnaire), et le Sharpe est celui d'un portefeuille quotidien à poids
égaux — jamais celui d'un empilement de lignes.

Simulation de la décision (jamais d'ordre réel) :
  espérance E = (p·gain − (1−p)·perte) × (volatilité connue × amplitude prédite) ; position si |E| dépasse `thr_mult` × coût d'un côté ;
  taille = volatilité annuelle visée / volatilité de l'actif (plafond `max_leverage`), réduite si le déficit attendu (queue 5 %) dépasse
  `es_budget` ; coûts = turnover × coût d'un côté + coût de détention (financement, swap).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from .calibration import brier, calibration_slope, expected_calibration_error, log_loss_vec, reliability_table, roc_auc
from .protocol import ProtocolPolicy, alpha_effective
from .stats import (bootstrap_mean_pvalue, bootstrap_sharpe, deflated_sharpe_both, effective_sample_size, minimum_detectable_auc, minimum_detectable_sharpe,
                    moments, paired_sharpe_test, stationary_bootstrap_indices)


@dataclass(frozen=True)
class DecisionParams:
    thr_mult: float
    vol_target: float
    max_leverage: float
    es_budget: float
    allow_short: bool
    ppy: int
    gain_u: float
    loss_u: float
    es_lo_u: float
    es_hi_u: float
    q05_u: float
    q95_u: float

    @classmethod
    def build(cls, policy: ProtocolPolicy, market, dist: dict) -> "DecisionParams":
        return cls(policy.thr_mult, policy.vol_target, policy.max_leverage, policy.es_budget, bool(market.allow_short), int(market.periods_per_year),
                   dist["gain_u"], dist["loss_u"], dist["es_lo_u"], dist["es_hi_u"], dist["q05_u"], dist["q95_u"])

    def as_dict(self) -> dict:
        return dict(self.__dict__)


# ---------------------------------------------------------------------------------------------------------------------
# Décision et rendements simulés
# ---------------------------------------------------------------------------------------------------------------------
def expected_return(p, scale, prm: DecisionParams):
    return (p * prm.gain_u - (1.0 - p) * prm.loss_u) * scale


def decide(p, s_hat, sig, cost, prm: DecisionParams) -> dict:
    """Espérance, côté (+1, −1, 0) et taille. `cost` : coût d'un côté, par ligne."""
    scale = sig * s_hat
    E = expected_return(p, scale, prm)
    thr = prm.thr_mult * cost
    side = np.where(E > thr, 1.0, np.where(E < -thr, -1.0, 0.0))
    if not prm.allow_short:
        side = np.maximum(side, 0.0)
    size = np.minimum(prm.max_leverage, prm.vol_target / (sig * np.sqrt(prm.ppy)))
    es = np.maximum(np.where(side >= 0, -prm.es_lo_u, prm.es_hi_u) * scale, 1e-9)
    size_es = prm.es_budget / es
    capped = (size_es < size) & (side != 0)
    size = np.minimum(size, size_es)
    return {"E": E, "side": side, "size": size, "pos": side * size, "es": es, "capped": capped, "scale": scale}


def prev_links(code: np.ndarray, did: np.ndarray) -> np.ndarray:
    """Pour chaque ligne, indice de la ligne du MÊME actif à la date précédente (−1 s'il n'y en a pas dans l'ensemble)."""
    order = np.lexsort((did, code))
    c, d = code[order], did[order]
    prev_sorted = np.full(len(order), -1, dtype=int)
    same = (c[1:] == c[:-1]) & (d[1:] == d[:-1] + 1)
    prev_sorted[1:][same] = order[:-1][same]
    prev = np.full(len(order), -1, dtype=int)
    prev[order] = prev_sorted
    return prev


def net_returns(pos, fwd_ret, cost, hold_long, hold_short, prev, horizon: int, cost_mult: float = 1.0) -> np.ndarray:
    """Rendement net de chaque ligne (en fraction du capital de l'actif) : gain − coûts de transaction − coût de détention."""
    simple = np.expm1(fwd_ret)
    hold = np.abs(pos) * np.where(pos > 0, hold_long, hold_short) * horizon
    if horizon == 1:
        pos_prev = np.where(prev >= 0, pos[np.maximum(prev, 0)], 0.0)
        trade = np.abs(pos - pos_prev) * cost * cost_mult
        return pos * simple - trade - hold
    trade = 2.0 * np.abs(pos) * cost * cost_mult
    return (pos * simple - trade - hold) / horizon


def daily_series(did: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Moyenne par date (portefeuille à poids égaux entre les actifs présents ce jour-là)."""
    uniq, inv = np.unique(did, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    cnt = np.bincount(inv)
    return uniq, sums / cnt


def sharpe_bar(x: np.ndarray) -> float:
    sd = float(np.std(x, ddof=1)) if len(x) > 2 else 0.0
    return float(np.mean(x) / sd) if sd > 1e-12 else 0.0


def max_drawdown(r: np.ndarray) -> float:
    eq = np.cumprod(1.0 + np.nan_to_num(r))
    return float((eq / np.maximum.accumulate(eq) - 1.0).min()) if len(eq) else 0.0


def expected_shortfall(r: np.ndarray, q: float = 0.05) -> float:
    """Perte moyenne (valeur positive) dans les q pires barres."""
    if len(r) < 20:
        return float("nan")
    cut = np.quantile(r, q)
    return float(-r[r <= cut].mean())


# ---------------------------------------------------------------------------------------------------------------------
# Discrimination par grappes de dates
# ---------------------------------------------------------------------------------------------------------------------
MAX_BOOT_ROWS = 200_000  # au-delà, le rééchantillonnage travaille sur un sous-ensemble tiré au hasard (l'incertitude vient des DATES, pas du nombre de lignes)


def _thin(p, y, did, max_rows: int, seed: int):
    if len(p) <= max_rows:
        return p, y, did
    keep = np.sort(np.random.default_rng(seed + 17).choice(len(p), size=max_rows, replace=False))
    return p[keep], y[keep], did[keep]


def cluster_auc(p, y, did, n_boot: int = 500, mean_block: float = 10, seed: int = 0, ci: float = 0.95, max_boot_rows: int = MAX_BOOT_ROWS) -> dict:
    p, y, did = (np.asarray(v) for v in (p, y, did))
    ok = np.isfinite(p) & np.isfinite(y)
    p, y, did = p[ok], y[ok], did[ok]
    auc0 = roc_auc(p, y) if len(p) > 1 else float("nan")
    n_full = int(len(p))
    p, y, did = _thin(p, y, did, max_boot_rows, seed)
    uniq, inv = np.unique(did, return_inverse=True)
    nd = len(uniq)
    out = {"auc": float(auc0), "n": n_full, "n_dates": int(nd), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": 1.0}
    if nd < 20 or not np.isfinite(auc0):
        return out
    order = np.argsort(inv, kind="stable")
    cnt = np.bincount(inv)
    ends = np.cumsum(cnt)
    groups = [order[e - c:e] for e, c in zip(ends, cnt)]
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(nd, n_boot, mean_block, rng)
    aucs = np.empty(n_boot)
    for b in range(n_boot):
        rows = np.concatenate([groups[i] for i in idx[b]])
        aucs[b] = roc_auc(p[rows], y[rows])
    aucs = aucs[np.isfinite(aucs)]
    if len(aucs):
        lo, hi = np.quantile(aucs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
        out.update(ci_low=float(lo), ci_high=float(hi), p_value=float((1 + np.sum(aucs <= 0.5)) / (len(aucs) + 1)))
    return out


def per_date_mean(did: np.ndarray, values: np.ndarray) -> np.ndarray:
    return daily_series(did, values)[1]


def cluster_rank_corr(score, target, did, n_boot: int = 500, mean_block: float = 10, seed: int = 0, max_boot_rows: int = MAX_BOOT_ROWS) -> dict:
    """Corrélation de rang (Spearman) entre le score et le rendement réalisé, sur toutes les lignes ; incertitude par blocs de DATES.

    Elle mesure à la fois le classement entre actifs un même jour et dans le temps pour un même actif, et reste définie avec un seul
    marché (le classement journalier standard ne l'est pas). Les rangs sont calculés une fois sur l'échantillon complet.
    """
    score, target, did = (np.asarray(v, dtype=float) for v in (score, target, did))
    ok = np.isfinite(score) & np.isfinite(target)
    score, target, did = score[ok], target[ok], did[ok]
    out = {"ic": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": 1.0, "n": int(len(score))}
    if len(score) < 50 or score.std() < 1e-12:
        return out
    out["ic"] = float(np.corrcoef(rankdata(score), rankdata(target))[0, 1])
    score, target, did = _thin(score, target, did, max_boot_rows, seed)
    ra, rb = rankdata(score), rankdata(target)
    uniq, inv = np.unique(did, return_inverse=True)
    nd = len(uniq)
    if nd < 20:
        return out
    order = np.argsort(inv, kind="stable")
    cnt = np.bincount(inv)
    ends = np.cumsum(cnt)
    groups = [order[e - c:e] for e, c in zip(ends, cnt)]
    idx = stationary_bootstrap_indices(nd, n_boot, mean_block, np.random.default_rng(seed))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        rows = np.concatenate([groups[i] for i in idx[b]])
        vals[b] = np.corrcoef(ra[rows], rb[rows])[0, 1]
    vals = vals[np.isfinite(vals)]
    if len(vals):
        lo, hi = np.quantile(vals, [0.025, 0.975])
        out.update(ci_low=float(lo), ci_high=float(hi), p_value=float((1 + np.sum(vals <= 0.0)) / (len(vals) + 1)))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Évaluation complète d'une fenêtre
# ---------------------------------------------------------------------------------------------------------------------
def simulate(arrays: dict, rows: np.ndarray, p, s_hat, prm: DecisionParams, horizon: int, cost_mult: float = 1.0, kind: str = "model") -> dict:
    """Décisions et rendements nets d'une stratégie sur `rows` : `model`, `passive` (toujours long à risque ciblé) ou `rule` (signe du rendement 20 j)."""
    a = arrays
    did, code, sig = a["date_id"][rows], a["code"][rows], a["sig"][rows]
    cost = a["cost"][rows]
    if kind == "model":
        dec = decide(p, s_hat, sig, cost, prm)
        pos = dec["pos"]
    else:
        size = np.minimum(prm.max_leverage, prm.vol_target / (sig * np.sqrt(prm.ppy)))
        if kind == "passive":
            side = np.ones(len(rows))
        else:
            r20 = a["X"][rows, a["r20_col"]]
            side = np.where(r20 > 0, 1.0, -1.0 if prm.allow_short else 0.0)
        pos = side * size
        dec = {"pos": pos, "side": side}
    prev = prev_links(code, did)
    net = net_returns(pos, a["fwd_ret"][rows], cost, a["hold_long"][rows], a["hold_short"][rows], prev, horizon, cost_mult)
    gross = net_returns(pos, a["fwd_ret"][rows], cost * 0.0, a["hold_long"][rows] * 0.0, a["hold_short"][rows] * 0.0, prev, horizon, 1.0)
    d_ids, daily = daily_series(did, net)
    _, daily_gross = daily_series(did, gross)
    return {"dec": dec, "net": net, "date_ids": d_ids, "daily": daily, "daily_gross": daily_gross, "turnover": float(np.mean(np.abs(pos - np.where(prev >= 0, pos[np.maximum(prev, 0)], 0.0))))}


def evaluate_window(arrays: dict, rows: np.ndarray, p, s_hat, prm: DecisionParams, horizon: int, base_rate: float, policy: ProtocolPolicy, n_boot: int, seed: int = 0,
                    symbols: list[str] | None = None, full: bool = True) -> dict:
    """Toutes les mesures d'une fenêtre (développement hors pli ou test final) pour un jeu de probabilités calibrées `p`."""
    a = arrays
    did, y = a["date_id"][rows], a["up"][rows]
    ppy = prm.ppy
    out: dict = {"n_rows": int(len(rows)), "n_dates": int(len(np.unique(did))), "n_assets": int(len(np.unique(a["code"][rows])))}
    out["discrimination"] = cluster_auc(p, y, did, n_boot, policy.mean_block, seed)
    bench = np.full(len(p), base_rate)
    d_ll = per_date_mean(did, log_loss_vec(p, y) - log_loss_vec(bench, y))
    d_br = per_date_mean(did, (p - y) ** 2 - (bench - y) ** 2)
    table = reliability_table(p, y, 10, 30)
    ece, n_rel = expected_calibration_error(table)
    out["calibration"] = {"brier": brier(p, y), "brier_benchmark": brier(bench, y), "brier_skill": float(1.0 - brier(p, y) / max(brier(bench, y), 1e-12)),
                          "log_loss": float(log_loss_vec(p, y).mean()), "log_loss_benchmark": float(log_loss_vec(bench, y).mean()), "log_loss_gain": float(-d_ll.mean()),
                          "ece": ece, "ece_reliable_bins": n_rel, "in_the_large": float(p.mean() - y.mean()), "slope": calibration_slope(p, y, n_boot=0), "reliability": table,
                          "p_better": bootstrap_mean_pvalue(d_ll, "less", min(n_boot, 500), policy.mean_block, seed)["p_value"],
                          "p_worse": bootstrap_mean_pvalue(d_ll, "greater", min(n_boot, 500), policy.mean_block, seed)["p_value"],
                          "brier_p_better": bootstrap_mean_pvalue(d_br, "less", min(n_boot, 500), policy.mean_block, seed)["p_value"]}
    sim = simulate(a, rows, p, s_hat, prm, horizon)
    daily = sim["daily"]
    sh = bootstrap_sharpe(daily, ppy, n_boot, policy.mean_block, seed) if len(daily) > 30 else {"sharpe": 0.0, "ci_low": float("nan"), "ci_high": float("nan"), "p_value": 1.0}
    sk, ku = moments(daily) if len(daily) > 3 else (0.0, 3.0)
    n_eff = effective_sample_size(daily)
    out["sharpe"] = {**sh, "sr_bar": sharpe_bar(daily), "mean_bar": float(np.mean(daily)), "n_obs": int(len(daily)), "n_eff": float(n_eff), "skew": sk, "kurtosis": ku,
                     "gross_sharpe": float(np.mean(sim["daily_gross"]) / max(np.std(sim["daily_gross"], ddof=1), 1e-12) * np.sqrt(ppy)) if len(daily) > 2 else 0.0,
                     "turnover": sim["turnover"], "exposure_mean": float(np.mean(np.abs(sim["dec"]["pos"]))), "share_in_market": float(np.mean(sim["dec"]["side"] != 0))}
    out["daily"] = {"date_ids": sim["date_ids"].tolist(), "net": daily.tolist()}
    # rendement attendu : couverture de l'intervalle et classement
    scale = a["sig"][rows] * s_hat
    u = a["fwd_ret"][rows] / scale
    cov = float(np.mean((u >= prm.q05_u) & (u <= prm.q95_u)))
    E = expected_return(p, scale, prm)
    ic = cluster_rank_corr(E, a["fwd_ret"][rows], did, min(n_boot, 500), policy.mean_block, seed)
    out["returns"] = {"coverage": cov, "nominal": 0.90, "ic_mean": ic["ic"], "ic_ci": [ic["ci_low"], ic["ci_high"]], "ic_p_value": ic["p_value"], "n_ic": ic["n"]}
    if not full:
        return out
    # références
    pas = simulate(a, rows, p, s_hat, prm, horizon, kind="passive")
    rul = simulate(a, rows, p, s_hat, prm, horizon, kind="rule")
    out["daily"]["passive"], out["daily"]["rule"] = pas["daily"].tolist(), rul["daily"].tolist()
    out["passive"] = {"sharpe": float(sharpe_bar(pas["daily"]) * np.sqrt(ppy)), "mean_bar": float(np.mean(pas["daily"])), "es5": expected_shortfall(pas["daily"]),
                      "max_drawdown": max_drawdown(pas["daily"])}
    out["rule"] = {"sharpe": float(sharpe_bar(rul["daily"]) * np.sqrt(ppy)), "mean_bar": float(np.mean(rul["daily"]))}
    out["paired"] = {"passive": paired_sharpe_test(daily, pas["daily"], ppy, n_boot, policy.mean_block, seed) if len(daily) > 30 else {"diff": 0.0, "p_value": 1.0},
                     "rule": paired_sharpe_test(daily, rul["daily"], ppy, n_boot, policy.mean_block, seed) if len(daily) > 30 else {"diff": 0.0, "p_value": 1.0}}
    # coûts défavorables
    costs = {}
    for name, mult in (("base", 1.0), ("adverse", 2.0), ("stress", 3.0)):
        s_ = simulate(a, rows, p, s_hat, prm, horizon, cost_mult=mult)["daily"]
        costs[name] = {"mult": mult, "sharpe": float(sharpe_bar(s_) * np.sqrt(ppy)), "mean_bar": float(np.mean(s_))}
    out["costs"] = costs
    out["risk"] = {"es5": expected_shortfall(daily), "es5_passive": out["passive"]["es5"], "max_drawdown": max_drawdown(daily),
                   "es_ratio": float(expected_shortfall(daily) / out["passive"]["es5"]) if out["passive"]["es5"] and out["passive"]["es5"] > 0 and np.isfinite(expected_shortfall(daily)) else float("nan")}
    # stabilité : 4 sous-périodes de dates
    blocks = []
    if len(daily) >= 40:
        for k, part in enumerate(np.array_split(np.arange(len(daily)), 4), start=1):
            seg = daily[part]
            blocks.append({"block": k, "n": int(len(part)), "mean_bar": float(seg.mean()), "sum": float(seg.sum()), "sharpe": float(sharpe_bar(seg) * np.sqrt(ppy))})
    out["blocks"] = blocks
    pos_sum = sum(max(b["sum"], 0.0) for b in blocks)
    out["stability"] = {"positive_blocks": int(sum(b["sum"] > 0 for b in blocks)), "max_block_share": float(max((max(b["sum"], 0.0) for b in blocks), default=0.0) / pos_sum) if pos_sum > 0 else 1.0}
    # puissance
    mde = minimum_detectable_sharpe(max(n_eff, 2.0), ppy, policy.alpha, policy.power)
    out["power"] = {"mde_sharpe_annual": float(mde), "mde_auc": float(minimum_detectable_auc(max(n_eff, 2.0), base_rate, policy.alpha, policy.power)), "n_eff": float(n_eff),
                    "adequate": bool(mde <= policy.max_plausible_sharpe)}
    # par actif (diagnostic : l'avantage est-il concentré sur un seul actif ?)
    if symbols is not None:
        codes = a["code"][rows]
        per = []
        for c in np.unique(codes):
            m = codes == c
            if m.sum() < 30 or len(np.unique(y[m])) < 2:
                continue
            per.append({"symbol": symbols[int(c)], "n": int(m.sum()), "auc": float(roc_auc(p[m], y[m])), "net_mean_bar": float(np.mean(sim["net"][m]))})
        out["per_asset"] = sorted(per, key=lambda r: -r["auc"])
        aucs = np.array([r["auc"] for r in per]) if per else np.array([])
        out["breadth"] = {"share_auc_above_half": float(np.mean(aucs > 0.5)) if len(aucs) else float("nan"), "n_assets": int(len(aucs))}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Les douze critères
# ---------------------------------------------------------------------------------------------------------------------
def criteria(ev: dict, policy: ProtocolPolicy, n_assets: int, n_dev_obs: int, n_looks: int, sr_trials: list[float], n_trials: int, nominal_dsr_obs: int | None = None) -> list[dict]:
    """Évalue les douze critères sur l'évaluation du test final `ev` ; chaque critère : {id, passed, value, threshold, detail}."""
    a_eff = alpha_effective(policy, n_looks)
    disc, cal, ret, sh, costs = ev["discrimination"], ev["calibration"], ev["returns"], ev["sharpe"], ev["costs"]
    slope = cal["slope"].get("slope", float("nan")) if isinstance(cal["slope"], dict) else float("nan")
    out = []

    def add(cid, passed, value, threshold, detail=""):
        out.append({"id": cid, "passed": bool(passed), "value": value, "threshold": threshold, "detail": detail})

    n_eff = ev["power"]["n_eff"]
    add("data_sufficient", n_assets >= policy.min_assets and n_dev_obs >= policy.min_dev_obs and ev["n_rows"] >= policy.min_test_obs and n_eff >= policy.min_n_eff_test,
        {"n_assets": n_assets, "n_dev_obs": n_dev_obs, "n_test_obs": ev["n_rows"], "n_eff": n_eff},
        {"min_assets": policy.min_assets, "min_dev_obs": policy.min_dev_obs, "min_test_obs": policy.min_test_obs, "min_n_eff": policy.min_n_eff_test})
    add("discrimination", np.isfinite(disc["auc"]) and disc["auc"] >= 0.5 + policy.min_auc_edge and disc["p_value"] <= a_eff, disc["auc"], {"min_auc": 0.5 + policy.min_auc_edge, "alpha": a_eff},
        f"p = {disc['p_value']:.3f}")
    add("calibration", cal["p_worse"] > a_eff and np.isfinite(cal["ece"]) and cal["ece"] <= policy.ece_max and np.isfinite(slope) and slope > 0, {"ece": cal["ece"], "slope": slope, "p_worse": cal["p_worse"]},
        {"ece_max": policy.ece_max, "slope_min": 0.0})
    add("return_distribution", policy.coverage_low <= ret["coverage"] <= policy.coverage_high and ret["ic_mean"] > 0 and ret["ic_p_value"] <= policy.ic_alpha,
        {"coverage": ret["coverage"], "ic": ret["ic_mean"], "ic_p": ret["ic_p_value"]}, {"coverage": [policy.coverage_low, policy.coverage_high], "ic_alpha": policy.ic_alpha})
    add("net_sharpe", sh["sharpe"] > 0 and sh["p_value"] <= a_eff, sh["sharpe"], {"alpha": a_eff}, f"p = {sh['p_value']:.3f}")
    dsr = deflated_sharpe_both(sh["sr_bar"], sh["n_obs"], sh["skew"], sh["kurtosis"], sr_trials, max(n_trials, 1)) if len(sr_trials) >= 2 else {"dsr": float("nan"), "n_trials": n_trials}
    add("dsr", np.isfinite(dsr["dsr"]) and dsr["dsr"] >= policy.dsr_min, dsr["dsr"], policy.dsr_min, f"{dsr.get('n_trials', n_trials)} essais")
    ev["dsr"] = dsr
    add("beats_passive", ev["paired"]["passive"]["diff"] > 0 and ev["paired"]["passive"]["p_value"] <= a_eff, ev["paired"]["passive"]["diff"], {"alpha": a_eff})
    add("beats_rule", ev["paired"]["rule"]["diff"] > 0 and ev["paired"]["rule"]["p_value"] <= a_eff, ev["paired"]["rule"]["diff"], {"alpha": a_eff})
    add("adverse_costs", costs["adverse"]["sharpe"] > 0, costs["adverse"]["sharpe"], 0.0)
    risk = ev["risk"]
    add("tail_risk", np.isfinite(risk["es_ratio"]) and risk["es_ratio"] <= policy.max_es_ratio and abs(risk["max_drawdown"]) <= policy.max_drawdown,
        {"es_ratio": risk["es_ratio"], "max_drawdown": risk["max_drawdown"]}, {"max_es_ratio": policy.max_es_ratio, "max_drawdown": policy.max_drawdown})
    st = ev["stability"]
    br = ev.get("breadth") or {}
    breadth_ok = (br.get("n_assets", 0) < policy.min_breadth_assets) or (np.isfinite(br.get("share_auc_above_half", float("nan"))) and br["share_auc_above_half"] >= policy.min_breadth_share)
    add("stability", st["positive_blocks"] >= policy.min_positive_blocks and st["max_block_share"] <= policy.max_block_share and breadth_ok, {**st, "share_assets_auc_above_half": br.get("share_auc_above_half")},
        {"min_positive_blocks": policy.min_positive_blocks, "max_block_share": policy.max_block_share, "min_share_assets_auc_above_half": policy.min_breadth_share if br.get("n_assets", 0) >= policy.min_breadth_assets else None},
        "l'avantage doit être réparti sur les marchés, pas concentré sur quelques-uns")
    add("looks", n_looks <= policy.max_looks, n_looks, policy.max_looks)
    return out
