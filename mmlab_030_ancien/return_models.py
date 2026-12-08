"""Modèles de rendement : estimer la DISTRIBUTION du rendement futur, pas seulement sa direction.

Cible : z = rendement capturable / volatilité EWMA connue à la décision (sans unité). Les sorties sont converties en
rendements en multipliant par la volatilité de la barre de décision.

Quatre estimateurs, du plus simple au plus riche (aucun réseau de neurones : un modèle complexe n'est accepté que s'il
améliore des références simples HORS ÉCHANTILLON, après coûts) :

* `uncond`    : quantiles empiriques de l'entraînement, identiques pour toutes les lignes. RÉFÉRENCE (aucune information).
* `ridge`     : moyenne conditionnelle par régression ridge + quantiles des résidus d'entraînement.
* `mixture`   : distribution conditionnelle COMPOSÉE : avec probabilité p (probabilité de hausse calibrée) le rendement suit la
                loi des hausses, avec probabilité 1 − p celle des baisses ; les deux lois ont chacune leur propre échelle
                conditionnelle (régression ridge sur log|z|). C'est E = p·G − (1−p)·L de la feuille de route, mais avec G et L
                CONDITIONNELS aux variables, et avec des queues distinctes pour les hausses et les baisses.
* `qgbm`      : régressions de quantiles par gradient boosting (perte de quantile).

Pour chaque ligne : moyenne, quantiles, déficit attendu (ES) de chaque queue, gain et perte moyens conditionnels.
`simulate_exposure` en déduit, SÉPARÉMENT, l'issue d'une exposition longue, d'une exposition courte et de l'absence
d'exposition : le côté court n'est pas supposé être l'opposé du côté long, car les queues ne sont pas symétriques.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .stats import bootstrap_mean_pvalue

# Grille de niveaux de probabilité, plus fine dans les queues (là où se joue le risque).
UGRID = np.unique(np.r_[np.linspace(0.005, 0.05, 10), np.linspace(0.06, 0.94, 45), np.linspace(0.95, 0.995, 10)])
ES_LEVEL = 0.05
LEVELS = (0.05, 0.5, 0.95)


def pinball(y, qhat, q: float) -> np.ndarray:
    d = np.asarray(y, dtype=float) - np.asarray(qhat, dtype=float)
    return np.maximum(q * d, (q - 1.0) * d)


def _tail_means(qfun, alpha: float = ES_LEVEL, m: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Moyennes des queues basse et haute d'une fonction quantile `qfun(niveaux (L,)) -> (N, L)`."""
    u_lo = (np.arange(m) + 0.5) * alpha / m
    lo = qfun(u_lo).mean(axis=1)
    hi = qfun(1.0 - u_lo).mean(axis=1)
    return lo, hi


class UncondReturn:
    """Référence sans information : la même distribution empirique pour toutes les lignes."""

    name, needs_p = "uncond", False

    def fit(self, X, z):
        z = np.asarray(z, dtype=float)
        self.zs = z.copy()
        self.q = np.quantile(z, UGRID)
        self.up, self.dn = z[z > 0], -z[z < 0]
        return self

    def predict(self, X, p=None) -> dict:
        n = len(X)
        rep = lambda a: np.repeat(np.asarray(a, dtype=float)[None, :], n, axis=0)  # noqa: E731
        qf = lambda u: rep(np.quantile(self.zs, u))  # noqa: E731
        lo, hi = _tail_means(qf)
        return {"mean": np.full(n, self.zs.mean()), "q": {lv: np.full(n, np.quantile(self.zs, lv)) for lv in LEVELS},
                "es_low": lo, "es_up": hi, "g": np.full(n, self.up.mean() if len(self.up) else 0.0), "l": np.full(n, self.dn.mean() if len(self.dn) else 0.0)}


class RidgeReturn:
    """Moyenne conditionnelle par ridge ; incertitude = quantiles des résidus d'entraînement (homoscédastique en unités de z)."""

    name, needs_p = "ridge", False

    def __init__(self, alpha: float = 3000.0):
        self.alpha = alpha

    def fit(self, X, z):
        self.sc = StandardScaler().fit(X)
        self.m = Ridge(alpha=self.alpha).fit(self.sc.transform(X), z)
        self.resid = np.asarray(z, dtype=float) - self.m.predict(self.sc.transform(X))
        self.up, self.dn = z[z > 0], -z[z < 0]
        return self

    def predict(self, X, p=None) -> dict:
        mu = self.m.predict(self.sc.transform(X))
        qf = lambda u: mu[:, None] + np.quantile(self.resid, u)[None, :]  # noqa: E731
        lo, hi = _tail_means(qf)
        return {"mean": mu, "q": {lv: mu + np.quantile(self.resid, lv) for lv in LEVELS}, "es_low": lo, "es_up": hi,
                "g": np.full(len(mu), self.up.mean() if len(self.up) else 0.0), "l": np.full(len(mu), self.dn.mean() if len(self.dn) else 0.0)}


class MixtureReturn:
    """Distribution composée : hausse avec probabilité p (loi des hausses, échelle conditionnelle), baisse sinon."""

    name, needs_p = "mixture", True

    def __init__(self, alpha: float = 500.0):
        self.alpha = alpha

    def fit(self, X, z):
        z = np.asarray(z, dtype=float)
        self.sc = StandardScaler().fit(X)
        Xs = self.sc.transform(X)
        self.parts = {}
        for side, sel in (("up", z > 0), ("dn", z < 0)):
            lm = np.log(np.abs(z[sel]))
            r = Ridge(alpha=self.alpha).fit(Xs[sel], lm)
            e = lm - r.predict(Xs[sel])
            self.parts[side] = (r, np.quantile(e, UGRID), float(np.mean(np.exp(e))))
        return self

    def _mus(self, X):
        Xs = self.sc.transform(X)
        return self.parts["up"][0].predict(Xs), self.parts["dn"][0].predict(Xs)

    def predict(self, X, p=None) -> dict:
        if p is None:
            raise ValueError("MixtureReturn exige la probabilité de hausse p")
        p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
        mu_up, mu_dn = self._mus(X)
        qu, qd = self.parts["up"][1], self.parts["dn"][1]

        def qfun(levels):
            lv = np.asarray(levels, dtype=float)[None, :]
            pp = p[:, None]
            s_dn = np.clip(lv / (1.0 - pp), 0.0, 1.0)  # position dans la partie « baisse », depuis la plus négative
            s_up = np.clip((lv - (1.0 - pp)) / pp, 0.0, 1.0)
            down = -np.exp(mu_dn[:, None] + np.interp(1.0 - s_dn, UGRID, qd))
            up = np.exp(mu_up[:, None] + np.interp(s_up, UGRID, qu))
            return np.where(lv <= 1.0 - pp, down, up)

        g = np.exp(mu_up) * self.parts["up"][2]
        l = np.exp(mu_dn) * self.parts["dn"][2]  # noqa: E741
        lo, hi = _tail_means(qfun)
        return {"mean": p * g - (1.0 - p) * l, "q": {lv: qfun([lv])[:, 0] for lv in LEVELS}, "es_low": lo, "es_up": hi, "g": g, "l": l}


class QuantileGBMReturn:
    """Régressions de quantiles par gradient boosting. ES = quantile + excès moyen des résidus d'entraînement dans la queue."""

    name, needs_p = "qgbm", False

    def __init__(self, max_iter: int = 60, max_depth: int = 2, seed: int = 0):
        self.max_iter, self.max_depth, self.seed = max_iter, max_depth, seed

    def fit(self, X, z):
        z = np.asarray(z, dtype=float)
        self.models = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=self.max_iter, max_depth=self.max_depth, learning_rate=0.05,
                                                        min_samples_leaf=60, l2_regularization=2.0, early_stopping=False, random_state=self.seed).fit(X, z)
                       for q in (ES_LEVEL, 0.5, 1.0 - ES_LEVEL)}
        qlo, qhi = self.models[ES_LEVEL].predict(X), self.models[1.0 - ES_LEVEL].predict(X)
        self.excess_lo = float(np.mean((z - qlo)[z <= qlo])) if np.any(z <= qlo) else 0.0
        self.excess_hi = float(np.mean((z - qhi)[z >= qhi])) if np.any(z >= qhi) else 0.0
        self.up, self.dn = z[z > 0], -z[z < 0]
        return self

    def predict(self, X, p=None) -> dict:
        q = np.sort(np.vstack([self.models[ES_LEVEL].predict(X), self.models[0.5].predict(X), self.models[1.0 - ES_LEVEL].predict(X)]), axis=0)  # quantiles non croisés
        return {"mean": q[1], "q": {0.05: q[0], 0.5: q[1], 0.95: q[2]}, "es_low": q[0] + self.excess_lo, "es_up": q[2] + self.excess_hi,
                "g": np.full(len(X), self.up.mean() if len(self.up) else 0.0), "l": np.full(len(X), self.dn.mean() if len(self.dn) else 0.0)}


RETURN_KINDS = {"uncond": UncondReturn, "ridge": RidgeReturn, "mixture": MixtureReturn, "qgbm": QuantileGBMReturn}


# ---------------------------------------------------------------------------
# Évaluation hors échantillon
# ---------------------------------------------------------------------------
def evaluate_return_distribution(dist: dict, z_true, z_baseline: dict | None = None, n_boot: int = 300, mean_block: float = 10, seed: int = 0) -> dict:
    """Erreur de rendement, perte de quantile, couverture de l'intervalle [q5, q95] et information du classement.

    `z_baseline` : mêmes sorties pour la référence sans information (`uncond`) ; sert aux gains relatifs.
    Couverture nominale de l'intervalle 5–95 % : 90 %.
    """
    y = np.asarray(z_true, dtype=float)
    ok = np.isfinite(y) & np.isfinite(dist["mean"])
    y = y[ok]
    mean = np.asarray(dist["mean"], dtype=float)[ok]
    out = {"n": int(len(y)), "mae": float(np.mean(np.abs(y - mean))), "rmse": float(np.sqrt(np.mean((y - mean) ** 2)))}
    cover = float(np.mean((y >= dist["q"][0.05][ok]) & (y <= dist["q"][0.95][ok]))) if len(y) else float("nan")
    out["coverage_90"] = cover
    out["coverage_ci95"] = [cover - 1.96 * np.sqrt(cover * (1 - cover) / max(len(y), 1)), cover + 1.96 * np.sqrt(cover * (1 - cover) / max(len(y), 1))]
    pin = {lv: pinball(y, dist["q"][lv][ok], lv) for lv in LEVELS}
    out["pinball"] = {str(lv): float(v.mean()) for lv, v in pin.items()}
    if len(y) >= 30:
        rho = spearmanr(mean, y)
        out["ic_spearman"] = float(rho.statistic) if np.isfinite(rho.statistic) else float("nan")
    if z_baseline is not None:
        b_mean = np.asarray(z_baseline["mean"], dtype=float)[ok]
        out["r2_oos_vs_baseline_mean"] = float(1.0 - np.sum((y - mean) ** 2) / max(np.sum((y - b_mean) ** 2), 1e-300))
        gains = {}
        d_all = []
        for lv in LEVELS:
            base = pinball(y, z_baseline["q"][lv][ok], lv)
            gains[str(lv)] = float(1.0 - pin[lv].mean() / max(base.mean(), 1e-300))
            d_all.append(pin[lv] - base)
        out["pinball_skill"] = gains
        d = np.mean(d_all, axis=0)  # écart moyen de perte de quantile (négatif : mieux que la référence)
        out["pinball_skill_mean"] = float(-d.mean() / max(np.mean([pinball(y, z_baseline["q"][lv][ok], lv).mean() for lv in LEVELS]), 1e-300))
        out["p_pinball_better"] = bootstrap_mean_pvalue(d, "less", n_boot, mean_block, seed)["p_value"] if len(d) >= 30 else 1.0
    return out


def asymmetry_report(dist: dict) -> dict:
    """Mesure de l'asymétrie des queues : la perte d'une position courte (queue haute) n'est pas l'opposé de celle d'une position longue."""
    lo, hi = np.asarray(dist["es_low"], dtype=float), np.asarray(dist["es_up"], dtype=float)
    ok = np.isfinite(lo) & np.isfinite(hi)
    return {"es_long_mean": float(lo[ok].mean()), "es_short_mean": float(-hi[ok].mean()),
            "ratio_short_over_long": float(hi[ok].mean() / abs(lo[ok].mean())) if abs(lo[ok].mean()) > 1e-12 else float("nan")}


# ---------------------------------------------------------------------------
# De la distribution à l'exposition simulée
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExposurePolicy:
    """Conversion distribution → exposition, fixée à l'avance. Aucun levier."""

    thr_mult: float = 1.0  # espérance nette requise = thr_mult × coût (un côté + détention sur l'horizon)
    vol_target: float = 0.10  # volatilité annuelle visée
    max_leverage: float = 1.0  # plafond d'exposition (1 = pas de levier)
    es_budget: float = 0.02  # perte moyenne maximale dans la queue 5 % d'UNE barre, rapportée au capital (limite de risque)
    min_edge_over_cost: float = 0.0


def simulate_exposure(dist: dict, vol, cost_long, cost_short, periods_per_year: int, policy: ExposurePolicy, allow_short: bool = True,
                      valid=None) -> dict:
    """Issues d'une exposition longue, courte et nulle (par unité de notionnel), puis exposition retenue.

    * longue  : P&L = r      → espérance, ES de la queue BASSE ;
    * courte  : P&L = −r     → espérance, ES de la queue HAUTE (la perte d'un vendeur est une hausse) ;
    * nulle   : 0.
    Les coûts diffèrent selon le côté (emprunt, funding). On retient le côté dont l'espérance nette dépasse `thr_mult × coût`,
    sinon aucune exposition ; la taille est la plus petite de la taille à volatilité cible et de la taille qui respecte le
    budget d'ES, plafonnée à `max_leverage`. L'exposition est un SIGNE × une taille.
    """
    vol = np.asarray(vol, dtype=float)
    mean_r = np.asarray(dist["mean"], dtype=float) * vol
    es_long = np.asarray(dist["es_low"], dtype=float) * vol  # négatif : perte moyenne des 5 % pires issues, par unité
    es_short = -np.asarray(dist["es_up"], dtype=float) * vol  # négatif : perte du vendeur dans la queue haute
    c_l, c_s = np.asarray(cost_long, dtype=float), np.asarray(cost_short, dtype=float)
    e_long = mean_r - policy.thr_mult * c_l
    e_short = -mean_r - policy.thr_mult * c_s
    if not allow_short:
        e_short = np.full_like(e_short, -np.inf)
    side = np.where((e_long > policy.min_edge_over_cost) & (e_long >= e_short), 1.0, np.where(e_short > policy.min_edge_over_cost, -1.0, 0.0))
    es_side = np.where(side > 0, es_long, np.where(side < 0, es_short, np.nan))
    size_vol = np.clip(policy.vol_target / (np.maximum(vol, 1e-12) * np.sqrt(periods_per_year)), 0.0, policy.max_leverage)
    size_es = np.where(np.isfinite(es_side) & (es_side < 0), policy.es_budget / np.maximum(-es_side, 1e-12), policy.max_leverage)
    size = np.minimum(np.minimum(size_vol, size_es), policy.max_leverage)
    limited = (side != 0) & (size_es < size_vol)
    if valid is not None:
        side = np.where(valid, side, 0.0)
    status = np.where(side > 0, "SIMULATED_LONG", np.where(side < 0, "SIMULATED_SHORT", "FLAT_NO_EDGE_AFTER_COSTS")).astype(object)
    status[limited & (side != 0)] = np.where(side[limited & (side != 0)] > 0, "SIMULATED_LONG_RISK_CAPPED", "SIMULATED_SHORT_RISK_CAPPED")
    return {"side": side, "exposure": side * size, "size": size, "status": status,
            "long": {"expected_gross": mean_r, "expected_net": e_long, "es": es_long, "p_gain": None},
            "short": {"expected_gross": -mean_r, "expected_net": e_short, "es": es_short},
            "flat": {"expected_net": np.zeros_like(mean_r)}, "es_selected": np.where(np.isfinite(es_side), es_side, es_long)}
