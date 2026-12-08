"""Protocole de validation, identique pour tous les marchés (Phases 5 à 8).

Pour chaque jeu de données :
  1. variables causales -> stratégie -> positions -> backtest net de coûts (exécution à la barre suivante) ;
  2. séparation chronologique : développement (validation glissante) puis TEST FINAL jamais utilisé pour choisir ;
  3. comparaison à des références (passif, règle simple, liquidités) par tests appariés ;
  4. stress des coûts, stabilité par sous-périodes, régimes de marché ;
  5. pré-enregistrement de chaque essai (le nombre d'essais sert à corriger le Sharpe).
Puis, pour l'ensemble de l'étude : contrôle du taux de fausses découvertes, Sharpe déflaté et verdict
selon des critères fixés AVANT d'observer les résultats.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .backtest import (ExecutionModel, apply_vol_target, block_stability, forward_return, performance_by_regime,
                       prediction_metrics, run_backtest, sharpe_ratio, summarize)
from .data import Dataset
from .features import GARCH11, VolRegimeDetector, build_features, ewma_vol, qlike_losses
from .models import BuyHold, Cash, Context, MLStrategy, Momentum, make_strategy
from .registry import ExperimentRegistry
from .stats import (benjamini_hochberg, bootstrap_sharpe, deflated_sharpe_ratio, moments, paired_sharpe_test,
                    robust_sharpe_variance)

CRITERIA = {
    "sharpe_net": "Sharpe net > 0 et p-value ajustée (taux de fausses découvertes) < seuil",
    "dsr": "Sharpe déflaté (après correction du nombre d'essais) ≥ seuil",
    "bat_passif": "Surpasse la référence passive (test apparié)",
    "bat_regle": "Surpasse la règle simple de référence (test apparié)",
    "couts_x2": "Reste positif si les coûts sont multipliés par 2",
    "stabilite": "Résultat non concentré sur un seul épisode (sous-périodes)",
    "coherence_dev": "Positif aussi sur la période de développement hors échantillon",
    "test_final_non_epuise": "Jeu de test final consulté un nombre raisonnable de fois",
}


@dataclass
class StudyConfig:
    name: str = "etude"
    hypothesis: str = (
        "Les informations observables à la clôture d'une séance apportent une information supplémentaire sur le "
        "rendement net de la séance suivante, après coûts, par rapport à des références simples."
    )
    candidates: tuple = ("momentum", "meanrev", "ridge", "gbm")
    train_min: int = 750  # barres minimum avant la première prévision
    refit_every: int = 126  # fréquence de ré-entraînement
    holdout_frac: float = 0.30  # part finale réservée au test final
    exec_price: str = "open"
    delay_bars: int = 1
    vol_target: float = 0.10  # volatilité annuelle visée, sans levier
    max_leverage: float = 1.0
    n_boot: int = 1000
    mean_block: int = 10
    stress_multipliers: tuple = (2.0, 3.0)
    alpha: float = 0.05
    dsr_min: float = 0.95
    min_positive_blocks: int = 3
    max_block_share: float = 0.60
    max_holdout_looks: int = 12
    seed: int = 0


@dataclass
class Outcome:
    exp_id: int
    symbol: str
    market: str
    model: str
    data_hash: str
    hold: dict
    dev: dict
    ci: tuple
    p_sharpe: float
    p_vs_passif: float
    p_vs_regle: float
    stress: dict
    blocks: dict
    sr_bar: float
    n_obs: int
    skew: float
    kurt: float
    pred: dict
    regimes: pd.DataFrame
    net_hold: pd.Series


@dataclass
class DatasetResult:
    dataset: Dataset
    t_hold: pd.Timestamp
    refs: dict
    outcomes: list
    vol_forecast: dict


def evaluate_dataset(ds: Dataset, cfg: StudyConfig, registry: ExperimentRegistry) -> DatasetResult:
    bars, mk = ds.bars, ds.market
    exe = ExecutionModel(cfg.exec_price, cfg.delay_bars)
    feats = build_features(bars, mk)
    ctx = Context(bars, feats, mk, exe)
    ppy, vol = mk.periods_per_year, feats["vol_ewma"]
    split = int(len(bars) * (1.0 - cfg.holdout_frac))
    t_hold, t_dev = bars.index[split], bars.index[cfg.train_min + cfg.delay_bars]

    def decide(strategy):
        tgt = strategy.target(ctx)
        if strategy.active and cfg.vol_target:
            tgt = apply_vol_target(tgt, vol, ppy, cfg.vol_target, cfg.max_leverage)
        return tgt

    def simulate(tgt, mult=1.0):
        return run_backtest(bars, tgt, mk, exe, mult, cfg.max_leverage)

    def hold_part(s):
        return s[s.index >= t_hold]

    refs = {}
    for name, strat in (("passif", BuyHold()), ("cash", Cash()), ("regle_simple", Momentum(250))):
        res = simulate(decide(strat))
        refs[name] = {"metrics": summarize(res, start=t_hold), "net": hold_part(res.net)}

    regimes = VolRegimeDetector(2, cfg.seed).fit(vol.iloc[:split]).predict(vol)  # ajusté sur le développement seul

    outcomes = []
    for name in cfg.candidates:
        strat = make_strategy(name, cfg.train_min, cfg.refit_every, cfg.seed)
        conf = {"study": asdict(cfg), "market": mk.name, "symbol": ds.symbol, "model": name, "data_hash": ds.data_hash,
                "market_assumptions": mk.cost_assumptions()}
        exp_id = registry.register(cfg.name, mk.name, ds.symbol, name, conf)
        try:
            tgt = decide(strat)
            res = simulate(tgt)
            hold = hold_part(res.net)
            m_hold = summarize(res, start=t_hold)
            m_dev = summarize(res, start=t_dev, end=t_hold)
            bs = bootstrap_sharpe(hold.to_numpy(), ppy, cfg.n_boot, cfg.mean_block, cfg.seed)
            vs = {k: paired_sharpe_test(hold.to_numpy(), refs[k]["net"].reindex(hold.index).to_numpy(), ppy,
                                        cfg.n_boot, cfg.mean_block, cfg.seed)["p_value"] for k in ("passif", "regle_simple")}
            stress = {m: sharpe_ratio(hold_part(simulate(tgt, m).net), ppy) for m in cfg.stress_multipliers}
            sd = hold.std(ddof=1)
            sk, ku = moments(hold)
            pred = {}
            if isinstance(strat, MLStrategy) and strat.pred_z_ is not None:
                expected = hold_part(strat.pred_z_ * vol)
                pred = prediction_metrics(expected, forward_return(bars, exe, strat.horizon).reindex(expected.index))
            out = Outcome(
                exp_id, ds.symbol, mk.name, name, ds.data_hash, m_hold, m_dev, (bs["ci_low"], bs["ci_high"]),
                bs["p_value"], vs["passif"], vs["regle_simple"], stress, block_stability(hold, ppy),
                float(hold.mean() / sd) if sd > 1e-12 else 0.0, len(hold), sk, ku, pred,
                performance_by_regime(hold, regimes, ppy), hold,
            )
            registry.complete(exp_id, conf, ds.data_hash, {"hold": m_hold, "dev": m_dev, "ci": out.ci, "p_sharpe": out.p_sharpe})
            registry.log_holdout_look(mk.name, ds.symbol, ds.data_hash, exp_id)
            outcomes.append(out)
        except Exception as exc:  # un essai échoué reste compté dans le nombre d'essais
            registry.fail(exp_id, repr(exc))
            raise

    lr = np.log(bars["close"]).diff()
    garch = GARCH11().fit(lr.iloc[1 : cfg.train_min])  # estimé une seule fois, puis figé
    forecasts = {"EWMA (λ=0,94)": ewma_vol(lr), "GARCH(1,1)": garch.forecast_vol(lr),
                 "Écart-type glissant 20": np.sqrt((lr**2).rolling(20).mean())}
    return DatasetResult(ds, t_hold, refs, outcomes, qlike_losses(lr, forecasts, cfg.train_min))


def finalize_study(results: list, cfg: StudyConfig, registry: ExperimentRegistry) -> pd.DataFrame:
    """Verdict de l'étude : tient compte de TOUS les essais (marchés × modèles), pas seulement du meilleur."""
    outs = [o for r in results for o in r.outcomes]
    n_trials = max(registry.count_trials(cfg.name), len(outs))
    p_adj = benjamini_hochberg([o.p_sharpe for o in outs])
    var_sr = robust_sharpe_variance([o.sr_bar for o in outs], float(np.mean([o.n_obs for o in outs])))
    rows = []
    for o, pa in zip(outs, p_adj):
        dsr = deflated_sharpe_ratio(o.sr_bar, o.n_obs, o.skew, o.kurt, n_trials, var_sr)
        looks = registry.holdout_looks(o.market, o.symbol, o.data_hash)
        checks = {
            "sharpe_net": bool(o.hold["sharpe"] > 0 and pa < cfg.alpha),
            "dsr": bool(dsr >= cfg.dsr_min),
            "bat_passif": bool(o.p_vs_passif < cfg.alpha),
            "bat_regle": bool(o.p_vs_regle < cfg.alpha),
            "couts_x2": bool(o.stress[cfg.stress_multipliers[0]] > 0),
            "stabilite": bool(o.blocks["n_positive"] >= cfg.min_positive_blocks and o.blocks["max_share"] <= cfg.max_block_share),
            "coherence_dev": bool(o.dev["sharpe"] > 0),
            "test_final_non_epuise": bool(looks <= cfg.max_holdout_looks),
        }
        failed = [k for k, ok in checks.items() if not ok]
        verdict = "AVANTAGE DÉMONTRÉ" if not failed else "NON DÉMONTRÉ"
        registry.set_verdict(o.exp_id, {"verdict": verdict, "checks": checks, "dsr": dsr, "p_adj": pa, "n_trials": n_trials})
        rows.append({
            "exp_id": o.exp_id, "symbole": o.symbol, "marché": o.market, "modèle": o.model,
            "sharpe_net": o.hold["sharpe"], "ic_bas": o.ci[0], "ic_haut": o.ci[1],
            "rend_ann": o.hold["ann_return"], "vol_ann": o.hold["ann_vol"], "max_dd": o.hold["max_dd"],
            "rotation": o.hold["turnover_ann"], "n_trans": o.hold["n_trades"],
            "esp_nette_trans": o.hold["expectancy_net"], "cout_ann": o.hold["cost_drag_ann"],
            "sharpe_brut": o.hold["gross_sharpe"], "sharpe_dev": o.dev["sharpe"],
            "p_brute": o.p_sharpe, "p_ajustee": pa, "dsr": dsr, "p_vs_passif": o.p_vs_passif, "p_vs_regle": o.p_vs_regle,
            "sharpe_couts_x2": o.stress[cfg.stress_multipliers[0]], "blocs_positifs": o.blocks["n_positive"],
            "verdict": verdict, "criteres_echoues": failed,
        })
    return pd.DataFrame(rows)
