"""Inférence statistique : incertitude des résultats et correction de la sélection (Phase 7).

* Bootstrap stationnaire (Politis & Romano) : conserve la dépendance temporelle des rendements.
* Probabilistic / Deflated Sharpe Ratio (Bailey & López de Prado, 2014) : tient compte de la
  non-normalité, de la longueur de l'échantillon et du NOMBRE d'essais réalisés.
* Benjamini-Hochberg : contrôle du taux de fausses découvertes quand on teste plusieurs marchés/modèles.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def stationary_bootstrap_indices(n: int, n_boot: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Indices de rééchantillonnage par blocs de longueur géométrique (moyenne `mean_block`)."""
    cols = np.arange(n)[None, :]
    starts = rng.integers(0, n, size=(n_boot, n))
    new = rng.random((n_boot, n)) < 1.0 / mean_block
    new[:, 0] = True
    last_new = np.maximum.accumulate(np.where(new, cols, 0), axis=1)
    base = np.take_along_axis(starts, last_new, axis=1)
    return (base + cols - last_new) % n


def _sharpe_rows(x: np.ndarray, periods_per_year: int) -> np.ndarray:
    sd = x.std(axis=1, ddof=1)
    return np.where(sd > 1e-12, x.mean(axis=1) / np.where(sd > 1e-12, sd, 1.0) * np.sqrt(periods_per_year), 0.0)


def bootstrap_sharpe(returns, periods_per_year: int, n_boot: int = 1000, mean_block: float = 10, seed: int = 0, ci: float = 0.95) -> dict:
    """Intervalle de confiance du Sharpe et p-value du test H0 : Sharpe <= 0 (rééchantillonnage recentré)."""
    r = np.asarray(returns, dtype=float)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(len(r), n_boot, mean_block, rng)
    obs = float(_sharpe_rows(r[None, :], periods_per_year)[0])
    boot = _sharpe_rows(r[idx], periods_per_year)
    null = _sharpe_rows((r - r.mean())[idx], periods_per_year)
    lo, hi = np.quantile(boot, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"sharpe": obs, "ci_low": float(lo), "ci_high": float(hi), "p_value": float((1 + np.sum(null >= obs)) / (n_boot + 1))}


def paired_sharpe_test(a, b, periods_per_year: int, n_boot: int = 1000, mean_block: float = 10, seed: int = 0) -> dict:
    """Test apparié H0 : Sharpe(a) <= Sharpe(b), mêmes dates rééchantillonnées pour a et b."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(len(a), n_boot, mean_block, rng)
    obs = float(_sharpe_rows(a[None, :], periods_per_year)[0] - _sharpe_rows(b[None, :], periods_per_year)[0])
    d = _sharpe_rows(a[idx], periods_per_year) - _sharpe_rows(b[idx], periods_per_year)
    return {"diff": obs, "p_value": float((1 + np.sum((d - obs) >= obs)) / (n_boot + 1))}


def moments(returns) -> tuple[float, float]:
    r = np.asarray(returns, dtype=float)
    return float(skew(r)), float(kurtosis(r, fisher=False))  # kurtosis brute (normale = 3)


def prob_sharpe_ratio(sr: float, sr_bench: float, n_obs: int, skew_: float = 0.0, kurt_: float = 3.0) -> float:
    """PSR : probabilité que le vrai Sharpe (par barre, non annualisé) dépasse `sr_bench`."""
    denom = np.sqrt(max(1e-12, 1.0 - skew_ * sr + (kurt_ - 1.0) / 4.0 * sr**2))
    return float(norm.cdf((sr - sr_bench) * np.sqrt(max(n_obs - 1, 1)) / denom))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Sharpe maximal attendu parmi `n_trials` essais sans aucun avantage réel (dispersion var_sr)."""
    if n_trials <= 1:
        return 0.0
    return float(np.sqrt(var_sr) * ((1 - EULER_GAMMA) * norm.ppf(1 - 1.0 / n_trials) + EULER_GAMMA * norm.ppf(1 - 1.0 / (n_trials * np.e))))


def deflated_sharpe_ratio(sr: float, n_obs: int, skew_: float, kurt_: float, n_trials: int, var_sr: float) -> float:
    """DSR : PSR évalué contre le Sharpe maximal que le hasard produirait après `n_trials` essais."""
    return prob_sharpe_ratio(sr, expected_max_sharpe(n_trials, var_sr), n_obs, skew_, kurt_)


def robust_sharpe_variance(sr_values, n_obs_mean: float) -> float:
    """Dispersion des Sharpe entre essais, estimée par la MAD (insensible à un essai très fort),
    avec pour plancher la variance d'échantillonnage sous H0 (1 / nombre d'observations)."""
    sr = np.asarray(sr_values, dtype=float)
    mad = np.median(np.abs(sr - np.median(sr))) if len(sr) else 0.0
    return float(max((1.4826 * mad) ** 2, 1.0 / max(n_obs_mean, 1.0)))


def benjamini_hochberg(p_values) -> np.ndarray:
    """p-values ajustées (taux de fausses découvertes) : à comparer au seuil q (ex. 5 %)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def bootstrap_mean_pvalue(x, side: str = "less", n_boot: int = 1000, mean_block: float = 10, seed: int = 0) -> dict:
    """Test bootstrap (blocs stationnaires, rééchantillonnage recentré) d'une moyenne contre 0.

    side="less"    : H1 « la moyenne est négative »  (ex. le modèle fait MOINS d'erreur que la référence) ;
    side="greater" : H1 « la moyenne est positive »  (ex. le modèle fait PLUS d'erreur que la référence).
    """
    if side not in ("less", "greater"):
        raise ValueError("side doit valoir 'less' ou 'greater'")
    r = np.asarray(x, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 10:
        return {"mean": float(r.mean()) if len(r) else float("nan"), "p_value": 1.0, "n": int(len(r))}
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(len(r), n_boot, mean_block, rng)
    obs = float(r.mean())
    null = (r - obs)[idx].mean(axis=1)
    hits = np.sum(null <= obs) if side == "less" else np.sum(null >= obs)
    return {"mean": obs, "p_value": float((1 + hits) / (n_boot + 1)), "n": int(len(r))}


def bootstrap_auc(p_up, up, n_boot: int = 1000, mean_block: float = 10, seed: int = 0, ci: float = 0.95) -> dict:
    """AUC (pouvoir de classement de la direction) avec intervalle et p-value du test H0 : AUC <= 0,5.

    Rééchantillonnage par blocs stationnaires des couples (probabilité, résultat) : la dépendance temporelle est
    préservée. p-value = part des AUC rééchantillonnées qui ne dépassent pas 0,5 (test unilatéral).
    """
    from scipy.stats import rankdata

    p = np.asarray(p_up, dtype=float)
    y = np.asarray(up, dtype=float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    n = len(p)
    if n < 30 or y.sum() in (0, n):
        return {"auc": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": 1.0, "n": int(n)}

    def auc_rows(pp: np.ndarray, yy: np.ndarray) -> np.ndarray:
        n1 = yy.sum(axis=1)
        n0 = pp.shape[1] - n1
        r1 = (rankdata(pp, axis=1) * yy).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (r1 - n1 * (n1 + 1) / 2) / (n1 * n0)

    obs = float(auc_rows(p[None, :], y[None, :])[0])
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(n, n_boot, mean_block, rng)
    boot = auc_rows(p[idx], y[idx])
    boot = boot[np.isfinite(boot)]
    lo, hi = np.quantile(boot, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"auc": obs, "ci_low": float(lo), "ci_high": float(hi), "p_value": float((1 + np.sum(boot <= 0.5)) / (len(boot) + 1)), "n": int(n)}


# ===========================================================================
# 0.3.0 — Outils de la validation scientifique
# ===========================================================================
# Sharpe déflaté : méthode PUBLIÉE (Bailey & López de Prado, 2014) et variante pragmatique de la 0.2.0.
#
#   PSR(SR*) = Φ( (SR − SR*)·√(T−1) / √(1 − γ3·SR + (γ4−1)/4·SR²) )          SR non annualisé, γ4 = kurtosis brute (3 si normal)
#   SR0      = √V · ( (1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)) )              V = variance TRANSVERSALE des Sharpe des N essais
#   DSR      = PSR(SR0)
#
# Hypothèses de la méthode : essais indépendants, Sharpe sans avantage réel sous H0, échantillons de même longueur. Si les essais
# sont corrélés, N doit être un nombre d'essais EFFECTIFS (inférieur au nombre brut) : prendre le nombre brut est prudent.
# Variante 0.2.0 : V estimée par la MAD (robuste à un essai très fort) avec un plancher 1/T. Elle peut sous-estimer V quand les
# essais sont peu dispersés ; la 0.3.0 retient donc, pour la décision, le seuil SR0 le PLUS exigeant des deux.
def deflated_sharpe_reference(sr: float, n_obs: float, skew_: float, kurt_: float, sr_trials, n_trials: int | None = None) -> dict:
    """Sharpe déflaté tel que publié : V = variance échantillon (ddof=1) des Sharpe (non annualisés) des essais."""
    s = np.asarray(sr_trials, dtype=float)
    s = s[np.isfinite(s)]
    n = int(n_trials) if n_trials is not None else int(len(s))
    if n < 2 or len(s) < 2:
        sr0, v = 0.0, float("nan")
    else:
        v = float(np.var(s, ddof=1))
        sr0 = expected_max_sharpe(n, v)
    return {"variant": "publie", "sr0": float(sr0), "var_sr": v, "n_trials": n,
            "dsr": prob_sharpe_ratio(sr, sr0, n_obs, skew_, kurt_)}


def deflated_sharpe_pragmatic(sr: float, n_obs: float, skew_: float, kurt_: float, sr_trials, n_trials: int | None = None) -> dict:
    """Variante de la 0.2.0 : dispersion par la MAD, plancher 1/T sous H0."""
    s = np.asarray(sr_trials, dtype=float)
    s = s[np.isfinite(s)]
    n = int(n_trials) if n_trials is not None else int(len(s))
    v = robust_sharpe_variance(s, float(n_obs))
    sr0 = expected_max_sharpe(n, v)
    return {"variant": "pragmatique_mad", "sr0": float(sr0), "var_sr": float(v), "n_trials": n,
            "dsr": prob_sharpe_ratio(sr, sr0, n_obs, skew_, kurt_)}


def deflated_sharpe_both(sr: float, n_obs: float, skew_: float, kurt_: float, sr_trials, n_trials: int | None = None) -> dict:
    """Les deux variantes ; la décision retient le seuil SR0 le plus exigeant (le DSR le plus bas)."""
    a = deflated_sharpe_reference(sr, n_obs, skew_, kurt_, sr_trials, n_trials)
    b = deflated_sharpe_pragmatic(sr, n_obs, skew_, kurt_, sr_trials, n_trials)
    kept = a if a["dsr"] <= b["dsr"] else b
    return {"publie": a, "pragmatique_mad": b, "retenu": kept["variant"], "dsr": kept["dsr"], "sr0": kept["sr0"], "n_trials": kept["n_trials"]}


def effective_sample_size(x, max_lag: int | None = None) -> float:
    """Taille d'échantillon effective d'une moyenne, corrigée de l'autocorrélation (poids de Bartlett, comme Newey-West).

    n_eff = n / (1 + 2·Σ_k (1 − k/(L+1))·ρ_k), plafonnée à n (prudence : une autocorrélation négative n'augmente pas n).
    Les rendements d'horizon h > 1 qui se chevauchent sont autocorrélés jusqu'au retard h−1 : ils réduisent n_eff.
    """
    r = np.asarray(x, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 10:
        return float(n)
    L = int(max_lag) if max_lag is not None else int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    L = max(1, min(L, n - 2))
    d = r - r.mean()
    den = float(np.dot(d, d))
    if den <= 1e-300:
        return float(n)
    rho = np.array([np.dot(d[k:], d[:-k]) / den for k in range(1, L + 1)])
    factor = 1.0 + 2.0 * float(np.sum((1.0 - np.arange(1, L + 1) / (L + 1.0)) * rho))
    return float(min(n, n / max(factor, 1.0 / n)))


def minimum_detectable_sharpe(n_eff: float, periods_per_year: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Plus petit Sharpe ANNUALISÉ détectable (test unilatéral H0 : SR ≤ 0) avec la puissance voulue, sous normalité approchée.

    SE(SR par barre) ≈ √((1 + SR²/2) / n_eff) (Lo, 2002) ; on résout SR = (z_α + z_puissance)·SE(SR) par itération.
    Un test qui ne détecte pas ce Sharpe ne prouve PAS l'absence d'avantage de taille inférieure.
    """
    k = float(norm.ppf(1 - alpha) + norm.ppf(power))
    n = max(float(n_eff), 2.0)
    sr = k / np.sqrt(n)
    for _ in range(50):
        sr = k * np.sqrt((1.0 + 0.5 * sr * sr) / n)
    return float(sr * np.sqrt(periods_per_year))


def minimum_detectable_auc(n_eff: float, base_rate: float = 0.5, alpha: float = 0.05, power: float = 0.80) -> float:
    """Plus petite AUC détectable (unilatéral, H0 : AUC = 0,5), erreur-type de Hanley & McNeil (1982) évaluée sous H1."""
    n1 = max(n_eff * base_rate, 2.0)
    n0 = max(n_eff * (1.0 - base_rate), 2.0)
    se0 = np.sqrt((n1 + n0 + 1.0) / (12.0 * n1 * n0))  # écart-type sous H0

    def se(a: float) -> float:
        q1, q2 = a / (2.0 - a), 2.0 * a * a / (1.0 + a)
        return float(np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0)))

    a = 0.5 + norm.ppf(1 - alpha) * se0
    for _ in range(100):  # point fixe : a − 0,5 = z_α·se0 + z_puissance·se(a)
        a = 0.5 + norm.ppf(1 - alpha) * se0 + norm.ppf(power) * se(min(max(a, 0.5), 0.999))
    return float(min(a, 1.0))


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Intervalle EXACT (Clopper-Pearson) d'une proportion k/n : le bon choix pour des taux proches de 0 (fausses promotions)."""
    from scipy.stats import beta

    if n <= 0:
        return (0.0, 1.0)
    a = (1.0 - conf) / 2.0
    lo = 0.0 if k <= 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta.ppf(1.0 - a, k + 1, n - k))
    return lo, hi


def wilson_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    z = float(norm.ppf(1 - (1 - conf) / 2))
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def worlds_needed_for_rate_bound(max_rate: float, conf: float = 0.95) -> int:
    """Nombre de mondes SANS aucune fausse promotion nécessaire pour borner le taux sous `max_rate` (borne exacte, k = 0)."""
    return int(np.ceil(np.log(1.0 - conf) / np.log(1.0 - max_rate)))


def worlds_needed_for_halfwidth(rate: float, half_width: float, conf: float = 0.95) -> int:
    """Nombre de mondes pour estimer un taux autour de `rate` avec une demi-largeur d'intervalle donnée (approximation normale)."""
    z = float(norm.ppf(1 - (1 - conf) / 2))
    return int(np.ceil(z * z * rate * (1.0 - rate) / half_width**2))


def expected_shortfall(x, alpha: float = 0.05) -> float:
    """Espérance conditionnelle des pertes au-delà du quantile alpha (valeur NÉGATIVE pour une perte) : moyenne des alpha pires."""
    r = np.sort(np.asarray(x, dtype=float)[np.isfinite(np.asarray(x, dtype=float))])
    if len(r) == 0:
        return float("nan")
    k = max(1, int(np.ceil(alpha * len(r))))
    return float(r[:k].mean())


def probability_of_backtest_overfitting(returns, n_blocks: int = 10, metric: str = "sharpe") -> dict:
    """PBO par validation croisée symétrique combinatoire (Bailey, Borwein, López de Prado & Zhu, 2017).

    `returns` : matrice (T observations × K essais) de rendements NETS de la MÊME période. Le temps est découpé en `n_blocks`
    blocs ; pour chaque moitié de blocs (« échantillon d'entraînement »), on retient l'essai qui y est le meilleur puis on mesure
    son rang sur la moitié complémentaire. PBO = part des découpages où ce rang est sous la médiane (logit du rang relatif ≤ 0).
    Un PBO élevé signale que la sélection du « meilleur » essai ne se généralise pas ; un PBO faible n'est pas un certificat de
    rentabilité. Nécessite K ≥ 2 essais ; les essais très corrélés réduisent l'information.
    """
    from itertools import combinations

    R = np.asarray(returns, dtype=float)
    if R.ndim != 2 or R.shape[1] < 2:
        return {"pbo": float("nan"), "n_splits": 0, "n_trials": int(R.shape[1]) if R.ndim == 2 else 0, "note": "au moins 2 essais requis"}
    T, K = R.shape
    S = int(n_blocks) - (int(n_blocks) % 2)
    if T < 2 * S:
        return {"pbo": float("nan"), "n_splits": 0, "n_trials": K, "note": "échantillon trop court pour ce nombre de blocs"}
    blocks = np.array_split(np.arange(T), S)

    def perf(rows: np.ndarray) -> np.ndarray:
        x = R[rows]
        if metric == "mean":
            return x.mean(axis=0)
        sd = x.std(axis=0, ddof=1)
        return np.where(sd > 1e-14, x.mean(axis=0) / np.where(sd > 1e-14, sd, 1.0), 0.0)

    logits = []
    for tr_blocks in combinations(range(S), S // 2):
        if 0 not in tr_blocks:  # symétrie : chaque partition est comptée une seule fois
            continue
        te_blocks = [b for b in range(S) if b not in tr_blocks]
        tr = np.concatenate([blocks[b] for b in tr_blocks])
        te = np.concatenate([blocks[b] for b in te_blocks])
        best = int(np.argmax(perf(tr)))
        oos = perf(te)
        rank = (np.sum(oos < oos[best]) + 0.5 * (np.sum(oos == oos[best]) - 1) + 1.0) / (K + 1.0)  # rang relatif dans ]0, 1[
        logits.append(np.log(rank / (1.0 - rank)))
    lg = np.asarray(logits)
    return {"pbo": float(np.mean(lg <= 0.0)), "n_splits": int(len(lg)), "n_trials": int(K), "logit_median": float(np.median(lg)),
            "note": "PBO = part des découpages où le meilleur essai de l'entraînement est sous la médiane hors échantillon"}
