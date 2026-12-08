"""Validation d'un modèle FIGÉ sur une fenêtre de données qu'il n'a jamais vues : l'ENVIRONNEMENT DE VALIDATION.

Un modèle n'est jamais jugé sur ses données d'entraînement. Ici il est appliqué, sans être modifié, à une fenêtre
postérieure à sa date de coupure, par le chemin exact de la production (`predict.score_frame`), puis soumis aux
MÊMES critères que ceux de la recherche (Phase 8) — Sharpe net corrigé des tests multiples, Sharpe déflaté,
comparaison aux références, coûts ×2, stabilité — auxquels s'ajoutent deux critères propres au cycle de vie :

  * `qualite_prediction` : les PROBABILITÉS doivent classer la direction mieux que le hasard hors échantillon
    (AUC > 0,5, test bootstrap). Le score de Brier, comparé à la fréquence de hausse glissante connue à l'instant de
    la décision, et la calibration sont mesurés et conservés comme référence du suivi, sans être bloquants : un signal
    faible ne peut pas démontrer de gain de Brier sur une fenêtre de quelques années. Qualité des prédictions et
    qualité de la stratégie sont deux choses distinctes : un modèle peut classer correctement la direction et perdre de l'argent ;
  * `bat_champion` : s'il existe un champion confirmé, le candidat doit le surpasser sur la MÊME fenêtre
    (test apparié). Un réentraînement ne remplace donc jamais automatiquement le meilleur modèle existant.

Tous les seuils sont fixés dans `ValidationPolicy` avant d'observer les résultats.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .backtest import (apply_vol_target, block_stability, prediction_metrics, probability_metrics, run_backtest,
                       summarize)
from .data import Dataset
from .feature_engineering import LabelSpec, make_features, make_labels, model_key, trailing_base_rate
from .models import BuyHold, Cash, Context, Momentum
from .predict import score_frame
from .registry import to_jsonable
from .stats import (benjamini_hochberg, bootstrap_auc, bootstrap_sharpe, deflated_sharpe_ratio, moments,
                    paired_sharpe_test, robust_sharpe_variance)

CRITERIA = {
    "observations_suffisantes": "Assez d'observations dans la fenêtre pour conclure quoi que ce soit",
    "sharpe_net": "Sharpe net > 0 et p-value ajustée (taux de fausses découvertes) < seuil",
    "dsr": "Sharpe déflaté (après correction du nombre d'essais) ≥ seuil",
    "bat_passif": "Surpasse la référence passive (test apparié)",
    "bat_regle": "Surpasse la règle simple de référence (test apparié)",
    "couts_x2": "Reste positif si les coûts sont multipliés par 2",
    "stabilite": "Résultat non concentré sur un seul épisode (sous-périodes)",
    "qualite_prediction": "Les probabilités classent la direction mieux que le hasard hors échantillon (AUC > 0,5, test bootstrap)",
    "bat_champion": "Surpasse le champion en place sur la même fenêtre (test apparié), s'il est lui-même confirmé",
    "fenetre_non_epuisee": "Fenêtre de validation consultée un nombre raisonnable de fois",
}
VALID, NOT_VALID = "VALIDÉ", "NON VALIDÉ"


@dataclass(frozen=True)
class ValidationPolicy:
    """Seuils de la porte de validation, fixés AVANT d'observer les résultats."""

    alpha: float = 0.05
    dsr_min: float = 0.95
    stress_multiplier: float = 2.0
    min_positive_blocks: int = 3
    max_block_share: float = 0.60
    n_boot: int = 1000
    mean_block: int = 10
    min_obs: int = 250  # barres minimum dans la fenêtre
    max_window_looks: int = 12  # nombre maximal de modèles testés sur la même fenêtre
    seed: int = 0


def _label_of(artifacts: dict[str, dict]) -> LabelSpec:
    labels = {tuple(sorted(a["label"].items())) for a in artifacts.values()}
    if len(labels) != 1:
        raise ValueError("les modèles comparés doivent avoir la même définition d'étiquette (horizon, délai, prix d'exécution)")
    return LabelSpec(**next(iter(artifacts.values()))["label"])


def evaluate_models(
    artifacts: dict[str, dict],
    dataset: Dataset,
    window_start_pos: int,
    policy: ValidationPolicy | None = None,
    champion_id: str | None = None,
    prior_evaluations: list[dict] | None = None,
) -> dict[str, dict]:
    """Évalue des modèles figés sur la fenêtre [window_start_pos, fin] et retourne un rapport JSON par version.

    `artifacts` : {identifiant de version: artefact}. Le champion éventuel (`champion_id`) en fait partie : il est
    re-validé sur la même fenêtre. `prior_evaluations` : modèles déjà testés sur cette même fenêtre (registre) ;
    ils comptent dans le nombre d'essais du Sharpe déflaté.
    """
    policy = policy or ValidationPolicy()
    prior = list(prior_evaluations or [])
    if not artifacts:
        raise ValueError("aucun modèle à évaluer")
    if champion_id is not None and champion_id not in artifacts:
        raise ValueError("champion_id doit figurer parmi les modèles évalués")
    bars, market = dataset.bars, dataset.market
    n = len(bars)
    if not 0 < window_start_pos < n - 2:
        raise ValueError("fenêtre de validation hors des données")
    label = _label_of(artifacts)
    exe, ppy = label.execution(), market.periods_per_year
    t0 = bars.index[window_start_pos]
    first = next(iter(artifacts.values()))
    max_lev, vol_target = first["decision"]["max_leverage"], first["decision"]["vol_target"]

    feats = make_features(bars, market)
    vol = feats["vol_ewma"]
    ctx = Context(bars, feats, market, exe)

    def masked(tgt: pd.Series) -> pd.Series:  # toute stratégie démarre à plat au début de la fenêtre : comparaison équitable
        return tgt.where(tgt.index >= t0, 0.0)

    def simulate(tgt: pd.Series, mult: float = 1.0):
        return run_backtest(bars, masked(tgt), market, exe, mult, max_lev)

    # -- références, sur la même fenêtre et dans les mêmes conditions d'exécution --------------------------
    refs = {}
    for name, strat in (("passif", BuyHold()), ("cash", Cash()), ("regle_simple", Momentum(250))):
        tgt = strat.target(ctx)
        if strat.active:
            tgt = apply_vol_target(tgt, vol, ppy, vol_target, max_lev)
        res = simulate(tgt)
        refs[name] = {"metrics": summarize(res, start=t0), "net": res.net[res.net.index >= t0]}

    # -- chaque modèle ----------------------------------------------------------------------------------
    raw: dict[str, dict] = {}
    for vid, art in artifacts.items():
        frame = score_frame(art, bars, market)
        res = simulate(frame["target"])
        hold = res.net[res.net.index >= t0]
        bs = bootstrap_sharpe(hold.to_numpy(), ppy, policy.n_boot, policy.mean_block, policy.seed)
        vs = {k: paired_sharpe_test(hold.to_numpy(), refs[k]["net"].reindex(hold.index).to_numpy(), ppy,
                                    policy.n_boot, policy.mean_block, policy.seed)["p_value"] for k in ("passif", "regle_simple")}
        stress = summarize(simulate(frame["target"], policy.stress_multiplier), start=t0)["sharpe"]
        sd = float(hold.std(ddof=1)) if len(hold) > 2 else 0.0
        skew_, kurt_ = moments(hold) if len(hold) > 3 else (0.0, 3.0)

        lab = make_labels(bars, label, vol)
        m = (bars.index >= t0) & frame["valid"].to_numpy() & lab["up"].notna().to_numpy()
        p, y = frame.loc[m, "p_up"], lab.loc[m, "up"]
        bench = trailing_base_rate(lab["up"], label, art["base_rate"]).loc[m]  # référence naïve connue à l'instant de la décision
        pm = probability_metrics(p, y, art["base_rate"], benchmark=bench)
        if "brier" in pm:  # écart avec la référence FIXE de l'entraînement, pour mémoire
            pm["bss_fixed_base_rate"] = 1.0 - pm["brier"] / float(np.mean((art["base_rate"] - y) ** 2))
        d = (p - y) ** 2 - (bench - y) ** 2  # écart de perte vs référence : < 0 si le modèle fait mieux
        skill = bootstrap_auc(p.to_numpy(), y.to_numpy(), policy.n_boot, policy.mean_block, policy.seed)
        raw[vid] = {
            "hold": hold, "metrics": summarize(res, start=t0), "bs": bs, "vs": vs, "stress": stress,
            "blocks": block_stability(hold, ppy) if len(hold) >= 8 else {"block_sharpes": [], "n_positive": 0, "max_share": 1.0},
            "sr_bar": float(hold.mean() / sd) if sd > 1e-12 else 0.0, "n_obs": int(len(hold)), "skew": skew_, "kurt": kurt_,
            "pm": pm, "skill": skill,
            "pred_err": prediction_metrics(frame.loc[m, "expected_return"], lab.loc[m, "ret"]),
            "loss_diff": {"n": int(len(d)), "mean": float(d.mean()) if len(d) else None,
                          "std": float(d.std(ddof=1)) if len(d) > 2 else None, "sample": [round(float(v), 8) for v in d.to_numpy()]},
        }

    # -- corrections pour essais multiples (toute la famille testée sur cette fenêtre) --------------------
    ids = list(raw)
    p_adj = dict(zip(ids, benjamini_hochberg([raw[v]["bs"]["p_value"] for v in ids])))
    sr_all = [r["sr_bar"] for r in prior if r.get("sr_bar") is not None] + [raw[v]["sr_bar"] for v in ids]
    n_trials = len(prior) + len(ids)
    var_sr = robust_sharpe_variance(sr_all, float(np.mean([raw[v]["n_obs"] for v in ids])))
    looks = n_trials

    def absolute_checks(vid: str) -> dict:
        r = raw[vid]
        dsr = deflated_sharpe_ratio(r["sr_bar"], r["n_obs"], r["skew"], r["kurt"], n_trials, var_sr)
        r["dsr"], r["p_adj"] = dsr, float(p_adj[vid])
        return {
            "observations_suffisantes": r["n_obs"] >= policy.min_obs,
            "sharpe_net": bool(r["bs"]["sharpe"] > 0 and p_adj[vid] < policy.alpha),
            "dsr": bool(dsr >= policy.dsr_min),
            "bat_passif": bool(r["vs"]["passif"] < policy.alpha),
            "bat_regle": bool(r["vs"]["regle_simple"] < policy.alpha),
            "couts_x2": bool(r["stress"] > 0),
            "stabilite": bool(r["blocks"]["n_positive"] >= policy.min_positive_blocks and r["blocks"]["max_share"] <= policy.max_block_share),
            "qualite_prediction": bool(np.isfinite(r["skill"]["auc"]) and r["skill"]["auc"] > 0.5 and r["skill"]["p_value"] < policy.alpha),
            "fenetre_non_epuisee": bool(looks <= policy.max_window_looks),
        }

    checks = {vid: absolute_checks(vid) for vid in ids}
    champion_confirmed = champion_id is not None and all(checks[champion_id].values())
    for vid in ids:
        if champion_id is None or vid == champion_id or not champion_confirmed:
            checks[vid]["bat_champion"] = True  # sans objet : pas de champion, c'est lui-même, ou il n'est plus confirmé
            raw[vid]["p_vs_champion"] = None
        else:
            p_champ = paired_sharpe_test(raw[vid]["hold"].to_numpy(), raw[champion_id]["hold"].reindex(raw[vid]["hold"].index).to_numpy(),
                                         ppy, policy.n_boot, policy.mean_block, policy.seed)["p_value"]
            raw[vid]["p_vs_champion"] = p_champ
            checks[vid]["bat_champion"] = bool(p_champ < policy.alpha)

    window = {"start": pd.Timestamp(t0).isoformat(), "end": pd.Timestamp(bars.index[-1]).isoformat(), "n_bars": int(n - window_start_pos)}
    reports = {}
    for vid in ids:
        r, ck = raw[vid], checks[vid]
        failed = [k for k, ok in ck.items() if not ok]
        reports[vid] = to_jsonable({
            "version_id": vid, "key": model_key(market.name, dataset.symbol, label), "is_champion": vid == champion_id,
            "window": window, "n_obs": r["n_obs"], "strategy": r["metrics"],
            "sharpe": {"value": r["bs"]["sharpe"], "ci_low": r["bs"]["ci_low"], "ci_high": r["bs"]["ci_high"],
                       "p_value": r["bs"]["p_value"], "p_adj": r["p_adj"], "sr_bar": r["sr_bar"]},
            "p_vs_passif": r["vs"]["passif"], "p_vs_regle": r["vs"]["regle_simple"], "p_vs_champion": r.get("p_vs_champion"),
            "stress_sharpe": r["stress"], "stress_multiplier": policy.stress_multiplier, "blocks": r["blocks"],
            "dsr": r["dsr"], "n_trials": n_trials, "var_sr": var_sr, "looks": looks,
            "prediction": r["pm"], "auc_test": r["skill"], "prediction_errors": r["pred_err"],
            "loss_diff": r["loss_diff"], "references": {k: v["metrics"] for k, v in refs.items()},
            "checks": ck, "failed": failed, "verdict": VALID if not failed else NOT_VALID,
            "policy": asdict(policy),
        })
    return reports
