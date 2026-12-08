"""Suivi : comparer prédictions et réalité, mesurer les erreurs, détecter la dégradation et la dérive.

Quatre mécanismes, du plus factuel au plus inférentiel :

1. RAPPROCHEMENT (`reconcile`) : quand le résultat d'une prédiction devient connu, il est inscrit dans le registre
   chaîné. La prédiction d'origine n'est jamais modifiée. Un résultat n'est inscrit que si la barre qui le
   détermine existe : on ne rapproche jamais une prédiction d'un futur qui n'est pas arrivé.
2. MESURE (`performance`, `strategy_performance`) : qualité des probabilités (AUC, Brier relatif à la fréquence glissante,
   calibration), erreurs du rendement espéré (MAE, RMSE), et résultat net de coûts des positions réellement émises.
3. DÉGRADATION : (a) CUSUM sur l'écart de perte entre le modèle et la référence naïve, avec un seuil calibré par
   rééchantillonnage pour que la probabilité de fausse alerte soit fixée (5 % sur 250 observations par défaut) ;
   (b) test bootstrap : le modèle fait-il significativement PLUS d'erreur que la référence naïve sur la fenêtre récente ?
4. DÉRIVE DES VARIABLES : la distribution récente de chaque variable est comparée à celle de l'entraînement (PSI) ; la
   p-value se lit contre le PSI de toutes les fenêtres de même longueur de l'entraînement (les régimes persistants de
   l'historique sont donc déjà dans la loi nulle), avec correction du taux de fausses découvertes entre variables.

LIMITES À CONNAÎTRE. Un signal faible ne se dégrade pas de façon détectable en quelques semaines : l'absence d'alerte n'est
pas une preuve que le modèle fonctionne encore. Le gain mesuré en validation est surestimé par la sélection (malédiction
du gagnant) ; la CUSUM suppose donc, prudemment, que seule une fraction (`skill_shrink`) de ce gain est réelle. Le
niveau de fausse alerte est calibré sous l'hypothèse que les conditions restent celles de la fenêtre de validation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import ExecutionModel, prediction_metrics, probability_metrics, run_backtest
from .data import Dataset
from .feature_engineering import LabelSpec, direction_labels, feature_matrix, trailing_base_rate
from .model_registry import ModelRegistry
from .registry import PaperLedger, to_jsonable
from .stats import benjamini_hochberg, bootstrap_mean_pvalue, bootstrap_sharpe, stationary_bootstrap_indices


@dataclass(frozen=True)
class MonitorPolicy:
    """Seuils du suivi, fixés à l'avance."""

    min_obs: int = 60  # prédictions résolues minimum avant d'émettre le moindre avis
    recent_window: int = 250  # fenêtre « récente » du test de dégradation
    alpha_degraded: float = 0.05
    skill_shrink: float = 0.5  # part du gain de validation supposée réelle (malédiction du gagnant)
    cusum_horizon: int = 250  # la probabilité de fausse alerte est fixée sur cette durée
    cusum_alpha: float = 0.05
    cusum_sims: int = 1000
    mean_block: int = 10
    drift_window: int = 250  # barres récentes comparées à l'entraînement
    drift_q: float = 0.01  # seuil de fausses découvertes entre variables
    drift_psi_floor: float = 0.25  # effet minimal (PSI, seuil conventionnel de « changement majeur ») pour qu'une dérive compte
    drift_bins: int = 5
    drift_broad_share: float = 1.0 / 3.0  # part de variables en dérive au-delà de laquelle la dérive est « large »
    seed: int = 0


# ---------------------------------------------------------------------------
# 1. Rapprochement prédictions / réalité
# ---------------------------------------------------------------------------
def reconcile(ledger: PaperLedger, dataset: Dataset, key: str, write: bool = True) -> dict:
    """Inscrit le résultat réalisé de toutes les prédictions dont l'issue est désormais connue (`write=False` : compte seulement).

    Trois situations distinctes (jamais confondues) :
      * résolue  : la barre de sortie existe, l'issue est inscrite avec ses erreurs (probabilité, rendement, intervalle, coût) ;
      * EN ATTENTE : la barre de sortie n'existe pas ENCORE (échéance dans le futur) : normal, rien à signaler ;
      * MANQUANTE : la barre de décision ou une des barres de prix nécessaires est ABSENTE ou invalide alors que l'échéance est
        passée : problème de données, signalé dans `missing` avec les empreintes concernées. Une issue manquante n'est jamais
        remplacée par une valeur de substitution.
    """
    preds = ledger.frame("prediction", key)
    if preds.empty:
        return {"n_predictions": 0, "new_outcomes": 0, "pending": 0, "skipped": 0, "missing": 0, "missing_hashes": []}
    outs = ledger.frame("prediction_outcome", key)
    done = set(outs["prediction_hash"]) if len(outs) else set()
    bars = dataset.bars
    index, n = bars.index, len(bars)
    new = pending = missing = 0
    missing_hashes: list[str] = []
    for row in preds[~preds["hash"].isin(done)].to_dict("records"):
        label = LabelSpec(int(row["horizon"]), int(row["delay_bars"]), row["exec_price"])
        pos = int(index.get_indexer([pd.Timestamp(row["asof"])])[0])
        if pos < 0:
            missing += 1  # la barre de décision n'existe plus dans les données : problème de données
            missing_hashes.append(row["hash"])
            continue
        end = pos + label.purge
        if end > n - 1:
            pending += 1  # l'issue n'est pas encore connue
            continue
        px = bars[label.exec_price].to_numpy(float)
        p0, p1 = px[pos + label.delay_bars], px[end]
        if not (np.isfinite(p0) and np.isfinite(p1) and p0 > 0 and p1 > 0):
            missing += 1
            missing_hashes.append(row["hash"])
            continue
        ret = float(p1 / p0 - 1.0)
        payload = {"asof": row["asof"], "realized_return": ret, "up": float(ret > 0), "resolved_at": pd.Timestamp(index[end]).isoformat(), "data_status": "ok"}
        p = row.get("p_up_calibrated", row.get("p_up"))
        if p is not None and np.isfinite(p):  # erreurs étendues : probabilité, rendement, intervalle, coût (§10.3)
            pc = float(np.clip(p, 1e-6, 1 - 1e-6))
            payload["brier"] = float((pc - payload["up"]) ** 2)
            payload["log_loss"] = float(-(payload["up"] * np.log(pc) + (1 - payload["up"]) * np.log(1 - pc)))
        er = row.get("expected_return")
        if er is not None and np.isfinite(er):
            payload["return_error"] = float(ret - er)
        iv = row.get("expected_return_interval")
        if isinstance(iv, (list, tuple)) and len(iv) == 2:
            payload["in_interval"] = bool(iv[0] <= ret <= iv[1])
        if row.get("estimated_cost") is not None and np.isfinite(row.get("estimated_cost")):
            payload["simulated_cost"] = float(row["estimated_cost"] * abs(row.get("simulated_exposure", row.get("position", 0.0)) or 0.0))
        if write:  # `write=False` : simple décompte (tableau de santé), rien n'est inscrit
            ledger.record_prediction_outcome(key, row["hash"], payload)
        new += 1
    return {"n_predictions": int(len(preds)), "new_outcomes": new, "pending": pending, "skipped": missing, "missing": missing, "missing_hashes": missing_hashes}


def prediction_frame(ledger: PaperLedger, key: str) -> pd.DataFrame:
    """Prédictions et résultats réalisés (NaN tant que l'issue n'est pas connue), triés par date de décision."""
    preds = ledger.frame("prediction", key)
    if preds.empty:
        return preds
    outs = ledger.frame("prediction_outcome", key)
    if outs.empty:
        merged = preds.assign(realized_return=np.nan, up=np.nan, resolved_at=None)
    else:
        o = outs[["prediction_hash", "realized_return", "up", "resolved_at"]].rename(columns={"prediction_hash": "hash"})
        merged = preds.merge(o, on="hash", how="left")
    merged["asof"] = pd.to_datetime(merged["asof"], utc=True)
    return merged.sort_values("asof").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Mesure
# ---------------------------------------------------------------------------
def benchmark_for(frame: pd.DataFrame, dataset: Dataset, label: LabelSpec, base_rate: float) -> np.ndarray:
    """Référence naïve (fréquence de hausse glissante connue) à l'instant de chaque prédiction."""
    up = direction_labels(dataset.bars, label)
    return trailing_base_rate(up, label, base_rate).reindex(pd.DatetimeIndex(frame["asof"])).to_numpy(float)


def performance(frame: pd.DataFrame, bench: np.ndarray, base_rate: float) -> dict:
    """Qualité des probabilités et des rendements espérés sur les prédictions dont l'issue est connue."""
    res = frame["up"].notna().to_numpy()
    if res.sum() < 30:
        return {"n_resolved": int(res.sum())}
    f = frame[res]
    out = probability_metrics(f["p_up"], f["up"], base_rate, benchmark=bench[res])
    out["n_resolved"] = int(res.sum())
    out["errors"] = prediction_metrics(f["expected_return"].reset_index(drop=True), f["realized_return"].reset_index(drop=True))
    return out


def realized_series(frame: pd.DataFrame, dataset: Dataset) -> tuple[pd.Series, pd.Series]:
    """(rendements nets de coûts des positions réellement émises, rendements nets du passif sur la même période).

    Les jours sans prédiction comptent comme « à plat » : un trou dans la production se paie, il ne s'efface pas.
    """
    bars, market = dataset.bars, dataset.market
    label = LabelSpec(int(frame["horizon"].iloc[0]), int(frame["delay_bars"].iloc[0]), frame["exec_price"].iloc[0])
    pos = pd.Series(frame["position"].to_numpy(float), index=pd.DatetimeIndex(frame["asof"]))
    tgt = pos[~pos.index.duplicated(keep="last")].reindex(bars.index).fillna(0.0)
    exe = ExecutionModel(label.exec_price, label.delay_bars)
    t0 = pd.Timestamp(frame["asof"].iloc[0])
    res = run_backtest(bars, tgt, market, exe, 1.0, max(1.0, float(np.abs(pos).max())))
    passive = run_backtest(bars, pd.Series(1.0, index=bars.index).where(bars.index >= t0, 0.0), market, exe, 1.0, 1.0)
    return res.net[res.net.index >= t0], passive.net[passive.net.index >= t0]


def strategy_performance(frame: pd.DataFrame, dataset: Dataset, n_boot: int = 500, mean_block: float = 10, seed: int = 0) -> dict:
    """Résultat NET DE COÛTS des positions réellement émises (plat les jours sans prédiction), comparé au passif."""
    if frame.empty:
        return {}
    net, passive = realized_series(frame, dataset)
    if len(net) < 20:
        return {"n_obs": int(len(net))}
    ppy = dataset.market.periods_per_year
    bs = bootstrap_sharpe(net.to_numpy(), ppy, n_boot, mean_block, seed)
    growth = float((1.0 + net).prod())
    equity = (1.0 + net).cumprod()
    return {"n_obs": int(len(net)), "sharpe": bs["sharpe"], "ci_low": bs["ci_low"], "ci_high": bs["ci_high"],
            "ann_return": growth ** (ppy / len(net)) - 1.0 if growth > 0 else float("nan"),
            "max_dd": float((equity / equity.cummax() - 1.0).min()), "passive_sharpe": float(passive.mean() / passive.std(ddof=1) * np.sqrt(ppy)) if passive.std(ddof=1) > 0 else 0.0,
            "cum_net": [float(v) for v in (equity - 1.0).iloc[:: max(1, len(net) // 400)]]}


# ---------------------------------------------------------------------------
# 3. Dégradation : CUSUM calibrée et test de dégradation
# ---------------------------------------------------------------------------
def calibrate_cusum(z_null: np.ndarray, k: float, horizon: int, alpha: float, n_sims: int, mean_block: float, seed: int) -> float:
    """Seuil h tel que, dans les conditions de la validation, P(au moins une alarme sur `horizon` observations) ≈ alpha.

    Les trajectoires « sous contrôle » sont rééchantillonnées par blocs stationnaires à partir de la fenêtre de
    validation (centrée, réduite) : queues épaisses et dépendance temporelle sont donc prises en compte.
    """
    n = len(z_null)
    horizon = min(horizon, n)
    rng = np.random.default_rng(seed)
    paths = z_null[stationary_bootstrap_indices(n, n_sims, mean_block, rng)[:, :horizon]]
    s = np.zeros(n_sims)
    smax = np.zeros(n_sims)
    for t in range(horizon):
        s = np.maximum(0.0, s + paths[:, t] - k)
        smax = np.maximum(smax, s)
    return float(np.quantile(smax, 1.0 - alpha))


def cusum_path(z: np.ndarray, k: float) -> np.ndarray:
    """Statistique CUSUM unilatérale (détection d'une hausse de l'écart de perte) : S_t = max(0, S_(t-1) + z_t − k)."""
    out, s = np.zeros(len(z)), 0.0
    for t, v in enumerate(np.asarray(z, dtype=float)):
        s = max(0.0, s + v - k)
        out[t] = s
    return out


def cusum_check(d_monitor: np.ndarray, reference: dict, policy: MonitorPolicy) -> dict:
    """CUSUM sur l'écart de perte (modèle − référence) des prédictions suivies, contre la référence de validation."""
    ref = np.asarray([] if reference.get("sample") is None else reference["sample"], dtype=float)
    ref = ref[np.isfinite(ref)]
    if len(ref) < 100:
        return {"available": False, "reason": "échantillon de validation trop court"}
    mu0, sd0 = float(ref.mean()), float(ref.std(ddof=1))
    if sd0 <= 1e-12 or mu0 >= 0:
        return {"available": False, "reason": "le modèle n'avait pas de gain mesurable en validation : rien à surveiller"}
    mu_ref = policy.skill_shrink * mu0  # gain supposé réel après correction de la malédiction du gagnant
    delta = -mu_ref / sd0  # écart, en unités d'écart-type, entre « gain conservé » et « gain perdu »
    k = max(0.5 * delta, 0.01)
    h = calibrate_cusum((ref - mu0) / sd0, k, policy.cusum_horizon, policy.cusum_alpha, policy.cusum_sims, policy.mean_block, policy.seed)
    z = (np.asarray(d_monitor, dtype=float) - mu_ref) / sd0
    path = cusum_path(z, k)
    hit = np.flatnonzero(path >= h)
    return {"available": True, "k": k, "h": h, "n": int(len(z)), "last": float(path[-1]) if len(path) else 0.0,
            "max": float(path.max()) if len(path) else 0.0, "alarm": bool(len(hit)), "first_alarm_index": int(hit[0]) if len(hit) else None,
            "reference_mean": mu0, "reference_std": sd0, "false_alarm_probability": policy.cusum_alpha, "horizon": policy.cusum_horizon}


def degradation_test(d_recent: np.ndarray, policy: MonitorPolicy) -> dict:
    """H1 : sur la fenêtre récente, le modèle fait significativement PLUS d'erreur que la référence naïve."""
    d = np.asarray(d_recent, dtype=float)[-policy.recent_window:]
    r = bootstrap_mean_pvalue(d, "greater", 1000, policy.mean_block, policy.seed)
    return {"n": int(len(d)), "mean_loss_diff": r["mean"], "p_value": r["p_value"], "degraded": bool(r["p_value"] < policy.alpha_degraded)}


def relationship_drift(p_recent, y_recent, reference_slope: float, policy: MonitorPolicy) -> dict:
    """Dérive de la RELATION entre variables et rendement : pente de calibration récente contre celle de la validation.

    Pente 1 : le score garde le même pouvoir d'information ; pente <= 0 : il n'en a plus (ou la relation est inversée). Alerte quand la
    borne haute de l'intervalle (bootstrap par blocs) de la pente récente est sous la moitié de la pente de référence.
    """
    from .calibration import calibration_slope

    p, y = np.asarray(p_recent, dtype=float)[-policy.recent_window:], np.asarray(y_recent, dtype=float)[-policy.recent_window:]
    s = calibration_slope(p, y, n_boot=500, mean_block=policy.mean_block, seed=policy.seed)
    ref = max(float(reference_slope), 0.0)
    if not np.isfinite(s["slope"]):
        return {"available": False, "n": int(len(p))}
    return {"available": True, "n": s["n"], "slope": s["slope"], "slope_ci": s["slope_ci"], "reference_slope": ref,
            "drift": bool(ref > 0 and s["slope_ci"][1] < 0.5 * ref), "rule": "borne haute de l'IC de la pente < 0,5 × pente de validation"}


def net_performance_check(recent_net, reference_mean_net: float, policy: MonitorPolicy) -> dict:
    """Détérioration du rendement NET : la moyenne récente est-elle significativement sous la moitié de celle de la validation ?"""
    x = np.asarray(recent_net, dtype=float)[-policy.recent_window:]
    if len(x) < 30:
        return {"available": False, "n": int(len(x))}
    target = policy.skill_shrink * float(reference_mean_net)
    r = bootstrap_mean_pvalue(x - target, "less", 1000, policy.mean_block, policy.seed)  # H1 : moyenne récente < cible
    return {"available": True, "n": int(len(x)), "recent_mean": float(x.mean()), "target_mean": target, "p_value": r["p_value"],
            "deteriorated": bool(r["p_value"] < policy.alpha_degraded and float(reference_mean_net) > 0)}


def execution_capacity_check(traded_value_recent, traded_value_reference, cost_rate_recent: float | None = None, cost_rate_reference: float | None = None,
                             min_ratio: float = 0.5, max_cost_ratio: float = 2.0) -> dict:
    """Dégradation de la capacité d'exécution simulée : valeur échangée médiane en baisse ou coût unitaire en hausse."""
    a, b = np.asarray(traded_value_recent, dtype=float), np.asarray(traded_value_reference, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 20 or len(b) < 20:
        return {"available": False, "reason": "valeur échangée indisponible : capacité non surveillée"}
    ratio = float(np.median(a) / max(np.median(b), 1e-300))
    out = {"available": True, "traded_value_ratio": ratio, "degraded_volume": bool(ratio < min_ratio)}
    if cost_rate_recent is not None and cost_rate_reference:
        out["cost_ratio"], out["degraded_cost"] = float(cost_rate_recent / cost_rate_reference), bool(cost_rate_recent > max_cost_ratio * cost_rate_reference)
    out["degraded"] = bool(out["degraded_volume"] or out.get("degraded_cost", False))
    return out


# ---------------------------------------------------------------------------
# 4. Dérive des variables
# ---------------------------------------------------------------------------
def _proportions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.bincount(np.searchsorted(edges, values), minlength=len(edges) + 1) / max(len(values), 1), 1e-4, None)


def _psi(expected_props: np.ndarray, actual: np.ndarray, edges: np.ndarray) -> float:
    """Population Stability Index : Σ (a − e)·ln(a / e) sur les tranches définies par les quantiles de l'entraînement."""
    a = _proportions(actual, edges)
    return float(np.sum((a - expected_props) * np.log(a / expected_props)))


def _window_psi_null(ref_col: np.ndarray, edges: np.ndarray, e_props: np.ndarray, m: int) -> np.ndarray:
    """PSI de TOUTES les fenêtres contiguës de longueur m de l'historique d'entraînement, face à l'ensemble de l'entraînement.

    C'est la loi du PSI « d'une fenêtre ordinaire de cette variable » : elle inclut d'office tout ce que l'entraînement
    contenait de variations de régime, quelle que soit leur durée, sans supposer de mémoire courte (un rééchantillonnage
    par blocs courts sous-estimerait la variabilité des régimes de volatilité persistants et déclencherait de fausses alertes).
    """
    n = len(ref_col)
    onehot = np.zeros((n + 1, len(edges) + 1))
    onehot[np.arange(1, n + 1), np.searchsorted(edges, ref_col)] = 1.0
    cum = onehot.cumsum(axis=0)
    a = np.clip((cum[m:] - cum[:-m]) / m, 1e-4, None)  # proportions par tranche, pour chaque fenêtre
    return ((a - e_props) * np.log(a / e_props)).sum(axis=1)


def feature_drift(reference: dict, recent: pd.DataFrame, policy: MonitorPolicy) -> dict:
    """Dérive de chaque variable : PSI de la fenêtre récente contre la loi du PSI des fenêtres de l'entraînement.

    p-value = part des fenêtres d'entraînement au PSI au moins aussi élevé ; correction du taux de fausses découvertes
    entre variables ; une dérive ne compte que si, en plus, son effet (PSI) atteint un plancher.
    """
    cols = list(reference["columns"])
    ref = np.asarray(reference["values"], dtype=float)
    rec = recent[cols].dropna()
    m = len(rec)
    if m < 30 or len(ref) - m + 1 < 100:
        return {"available": False, "reason": f"{m} observation(s) récente(s) pour {len(ref)} d'entraînement : trop peu pour comparer"}
    rows = []
    for j, c in enumerate(cols):
        r = ref[:, j]
        r = r[np.isfinite(r)]
        edges = np.unique(np.quantile(r, np.linspace(0, 1, policy.drift_bins + 1)[1:-1]))
        e = _proportions(r, edges)
        obs = _psi(e, rec[c].to_numpy(float), edges)
        null = _window_psi_null(r, edges, e, m)
        rows.append({"feature": c, "psi": obs, "p_value": float((1 + np.sum(null >= obs)) / (len(null) + 1))})
    table = pd.DataFrame(rows)
    table["p_adj"] = benjamini_hochberg(table["p_value"].to_numpy())
    table["flagged"] = (table["p_adj"] < policy.drift_q) & (table["psi"] >= policy.drift_psi_floor)
    share = float(table["flagged"].mean())
    level = "none" if share == 0 else ("broad" if share >= policy.drift_broad_share else "partial")
    return {"available": True, "n_recent": int(m), "n_features": len(cols), "n_flagged": int(table["flagged"].sum()), "share_flagged": share,
            "level": level, "flagged": table.loc[table["flagged"], "feature"].tolist(), "table": table.to_dict("records")}


# ---------------------------------------------------------------------------
# Bilan de santé
# ---------------------------------------------------------------------------
def health_check(registry: ModelRegistry, ledger: PaperLedger, dataset: Dataset, key: str, policy: MonitorPolicy | None = None) -> dict:
    """Bilan du champion : mesures, dégradation, dérive, statut et recommandation de réentraînement.

    Statuts : `no_champion`, `insufficient_data`, `ok`, `warning` (alerte CUSUM, dérive large ou champion non confirmé),
    `degraded` (le modèle fait significativement plus d'erreur que la référence naïve récemment).
    """
    policy = policy or MonitorPolicy()
    champion = registry.champion(key)
    if champion is None:
        # Rien à surveiller : l'absence de modèle n'est pas une alerte. Seule l'échéance périodique relance une tentative
        # (chaque tentative est un « regard » de plus sur la fenêtre de validation ; il ne faut pas les multiplier).
        return {"key": key, "status": "no_champion", "reasons": ["aucun modèle validé : prochaine tentative à l'échéance périodique"],
                "should_retrain": False}
    art = registry.load(champion["version_id"])
    label = LabelSpec(**art["label"])
    validation = champion["validation_json"] or {}
    since = pd.Timestamp(validation["window"]["end"]) if validation.get("window") else None
    frame = prediction_frame(ledger, key)
    if not frame.empty:
        frame = frame[frame["model_version"] == champion["version_id"]]
        if since is not None:
            frame = frame[frame["asof"] > since]
        frame = frame.reset_index(drop=True)
    resolved = frame[frame["up"].notna()].reset_index(drop=True) if len(frame) else frame
    bench_all = benchmark_for(frame, dataset, label, art["base_rate"]) if len(frame) else np.array([])
    bench = bench_all[frame["up"].notna().to_numpy()] if len(frame) else np.array([])

    reasons: list[str] = []
    out: dict = {"key": key, "model_version": champion["version_id"], "model_confirmed": champion["confirmed"],
                 "asof": pd.Timestamp(dataset.bars.index[-1]).isoformat(), "n_predictions": int(len(frame)), "n_resolved": int(len(resolved)),
                 "monitored_since": since.isoformat() if since is not None else None}
    if not champion["confirmed"]:
        reasons.append("le champion n'a pas été confirmé par la dernière validation")
    drift_recent = feature_matrix(dataset.bars, dataset.market, art["reference"]["columns"])[0].iloc[-policy.drift_window:]
    out["drift"] = feature_drift(art["reference"], drift_recent, policy)
    if out["drift"].get("available") and out["drift"]["level"] == "broad":
        reasons.append(f"dérive large des variables ({out['drift']['n_flagged']}/{out['drift']['n_features']})")

    if len(resolved) < policy.min_obs:
        out.update(status="insufficient_data" if not reasons else "warning", performance={"n_resolved": int(len(resolved))}, strategy={},
                   cusum={"available": False, "reason": f"{len(resolved)} prédiction(s) résolue(s) < {policy.min_obs}"}, degradation={})
        out["reasons"] = reasons or [f"{len(resolved)} prédiction(s) résolue(s) < {policy.min_obs} : trop tôt pour conclure"]
        out["should_retrain"] = bool(reasons)
        return to_jsonable(out)

    d = (resolved["p_up"].to_numpy(float) - resolved["up"].to_numpy(float)) ** 2 - (bench - resolved["up"].to_numpy(float)) ** 2
    out["performance"] = performance(frame, bench_all, art["base_rate"])
    out["strategy"] = strategy_performance(frame, dataset, seed=policy.seed)
    out["cusum"] = cusum_check(d, validation.get("loss_diff") or {}, policy)
    out["degradation"] = degradation_test(d, policy)
    status = "ok"
    if out["cusum"].get("alarm"):
        status = "warning"
        reasons.append("alerte CUSUM : l'écart de perte vs la référence naïve s'est détérioré durablement")
    if reasons:
        status = "warning"
    if out["degradation"]["degraded"]:
        status = "degraded"
        reasons.append("sur la fenêtre récente, le modèle fait significativement plus d'erreur que la référence naïve")
    out.update(status=status, reasons=reasons or ["aucune anomalie détectée (ce qui ne prouve pas que le modèle fonctionne encore)"],
               should_retrain=status in ("warning", "degraded"))
    return to_jsonable(out)


# ---------------------------------------------------------------------------
# 6. Tableau de santé (livrable E : rapport de suivi)
# ---------------------------------------------------------------------------
def health_board(registry: ModelRegistry, ledger: PaperLedger, dataset: Dataset, key: str, policy: MonitorPolicy | None = None, review_every_days: int = 180) -> dict:
    """Tout ce qu'il faut savoir sur l'état d'une famille de modèles, au même endroit.

    Dernier entraînement et dernière validation, champion et empreinte, prédictions émises / résolues / EN ATTENTE / MANQUANTES,
    calibration et performance nette récentes, dérives, capacité d'exécution, état du champion et prochaine échéance.
    Un champion sans prédiction résolue depuis sa validation est « trop tôt pour conclure » : ce n'est ni un succès ni un échec.
    """
    policy = policy or MonitorPolicy()
    health = health_check(registry, ledger, dataset, key, policy)
    champ = registry.champion(key)
    counts = reconcile(ledger, dataset, key, write=False)
    preds = ledger.frame("prediction", key)
    outs = ledger.frame("prediction_outcome", key)
    board: dict = {"key": key, "asof": pd.Timestamp(dataset.bars.index[-1]).isoformat(), "health": health,
                   "predictions": {"issued": int(len(preds)), "resolved": int(len(outs)), "resolvable_now": int(counts["new_outcomes"]), "pending": int(counts["pending"]),
                                   "missing": int(counts["missing"])}, "state": "no_champion", "champion": None, "last_training": None, "last_validation": None,
                   "recent": {}, "alerts": [], "next_review": None}
    if champ is None:
        return to_jsonable(board)
    v = champ.get("validation_json") or {}
    meta = champ.get("meta_json")
    if isinstance(meta, str):
        import json as _json

        meta = _json.loads(meta)
    board["champion"] = {"version_id": champ["version_id"], "confirmed": bool(champ["confirmed"]), "promoted_at": champ.get("promoted_at"),
                         "artifact_sha256": champ.get("artifact_sha256"), "protocol_hash": v.get("protocol_hash"), "method": (meta or {}).get("method")}
    board["last_training"] = champ.get("trained_at")
    board["last_validation"] = {"status": v.get("status"), "window": v.get("window"), "power": v.get("power"), "dsr": v.get("dsr")}
    if len(outs) and "brier" in outs.columns:
        o = outs.tail(policy.recent_window)
        board["recent"]["calibration"] = {"n": int(len(o)), "brier": float(o["brier"].mean()), "log_loss": float(o["log_loss"].mean()) if "log_loss" in o else None,
                                          "interval_coverage": float(o["in_interval"].mean()) if "in_interval" in o else None, "nominal_coverage": 0.90}
        if "simulated_cost" in o:
            board["recent"]["costs"] = {"mean_simulated_cost": float(o["simulated_cost"].mean()), "total_simulated_cost": float(o["simulated_cost"].sum())}
    strat = health.get("strategy") or {}
    if strat:
        board["recent"]["net_performance"] = strat
        board["recent"]["simulated_drawdown"] = strat.get("max_dd", strat.get("max_drawdown"))
    drift = health.get("drift") or {}
    if drift.get("available") and drift.get("level") in ("some", "broad"):
        board["alerts"].append(f"dérive des variables : {drift.get('n_flagged')}/{drift.get('n_features')}")
    board["alerts"] += [r for r in health.get("reasons", []) if "aucune anomalie" not in r and "trop tôt" not in r]
    state = "unconfirmed" if not champ["confirmed"] else "confirmed"
    if health.get("status") == "degraded":
        state = "degraded"
    board["state"] = state
    if champ.get("promoted_at"):
        board["next_review"] = (pd.Timestamp(champ["promoted_at"]) + pd.Timedelta(days=review_every_days)).isoformat()
    return to_jsonable(board)
