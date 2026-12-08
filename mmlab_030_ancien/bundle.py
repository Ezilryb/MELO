"""Artefact de modèle de schéma 2 (« bundle ») et calcul des prédictions.

Un bundle regroupe tout ce qui est nécessaire pour produire une prédiction, et rien d'autre : classifieurs + calibrateurs
(appris sur une fenêtre distincte de l'entraînement), poids d'ensemble, modèle de distribution des rendements, règle
d'exposition, schéma des variables et empreintes (contrat, protocole, données, code).

`score_bundle` est la SEULE fonction qui transforme des barres en prédictions : la validation, le simulateur et la
production l'appellent toutes. Le chemin qui a été validé est donc exactement celui qui sert en production.

Ce module est importé par l'environnement de PRÉDICTION : il n'importe ni l'entraînement ni la recherche.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .calibration import logit  # noqa: F401  (réexporté pour les objets sérialisés)
from .cost_models import estimated_costs
from .ensemble import combine
from .feature_engineering import LabelSpec, feature_matrix, schema_hash, valid_rows
from .markets import MarketSpec
from .return_models import ExposurePolicy, simulate_exposure

BUNDLE_SCHEMA = 2

# Statuts de décision simulée inscrits avec chaque prédiction.
DECISION_STATUSES = (
    "SIMULATED_LONG", "SIMULATED_SHORT", "SIMULATED_LONG_RISK_CAPPED", "SIMULATED_SHORT_RISK_CAPPED",
    "FLAT_NO_EDGE_AFTER_COSTS",  # le modèle est valide mais l'espérance nette ne dépasse pas les coûts
    "NO_CONFIRMED_EDGE",  # aucun avantage confirmé : le champion n'a pas été confirmé par sa dernière validation
    "INSUFFICIENT_HISTORY",  # variables indisponibles à cette date
)


class SchemaMismatchError(ValueError):
    """Les données fournies ne correspondent pas au schéma de variables du modèle."""


def score_bundle(bundle: dict, bars: pd.DataFrame, market: MarketSpec, scenario: str = "base") -> pd.DataFrame:
    """Prédictions pour CHAQUE barre de décision (calcul causal, vectorisé).

    Colonnes : p_up (= probabilité calibrée, compatibilité), p_up_raw, p_up_calibrated, expected_return (fraction, sur l'horizon),
    q05/q50/q95 (rendements), es_long / es_short (déficit attendu 5 % d'une position longue / courte, par unité de notionnel),
    expected_shortfall (celui du côté retenu), cost_long / cost_short / estimated_cost, side, size, exposure, target, status, vol, valid.
    """
    cols = list(bundle["feature_columns"])
    label = LabelSpec(**bundle["label"])
    if schema_hash(cols, label) != bundle["schema_hash"]:
        raise SchemaMismatchError("artefact incohérent : le schéma enregistré ne correspond pas à ses colonnes")
    try:
        X, vol = feature_matrix(bars, market, cols)
    except KeyError as exc:
        raise SchemaMismatchError(str(exc)) from exc
    lag = int(bundle.get("feature_lag_bars", 0))
    if lag:
        X = X.shift(lag)  # disponibilité différée : une variable en retard de `lag` barres
    ok = valid_rows(X) & vol.notna().to_numpy() & (vol.to_numpy(float) > 0)
    n = len(bars)
    Xv = X.to_numpy(float)
    vv = vol.to_numpy(float)

    def blank() -> np.ndarray:
        return np.full(n, np.nan)

    raw, cal = {}, {}
    for kind, c in bundle["classifiers"].items():
        r, q = blank(), blank()
        if ok.any():
            r[ok] = c["estimator"].predict_proba(Xv[ok])[:, 1]
            q[ok] = c["calibrator"].predict(r[ok])
        raw[kind], cal[kind] = r, q
    ens = bundle["ensemble"]
    members, w = list(ens["members"]), np.asarray(ens["weights"], dtype=float)
    p_cal, p_raw = blank(), blank()
    out = {k: blank() for k in ("expected_return", "q05", "q50", "q95", "es_long", "es_short", "expected_shortfall", "exposure", "size", "side")}
    status = np.full(n, "INSUFFICIENT_HISTORY", dtype=object)
    c_long_s, c_short_s = estimated_costs(bars, market, label.horizon, scenario)
    c_long, c_short = c_long_s.to_numpy(float), c_short_s.to_numpy(float)
    if ok.any():
        p_cal[ok] = combine([cal[k][ok] for k in members], w)
        p_raw[ok] = combine([raw[k][ok] for k in members], w)
        dist = bundle["return_model"]["model"].predict(Xv[ok], p_cal[ok])
        dec = bundle["decision"]
        pol = ExposurePolicy(**{k: dec[k] for k in ExposurePolicy.__dataclass_fields__ if k in dec})
        ex = simulate_exposure(dist, vv[ok], c_long[ok], c_short[ok], market.periods_per_year, pol, market.allow_short)
        v = vv[ok]
        out["expected_return"][ok] = dist["mean"] * v
        out["q05"][ok], out["q50"][ok], out["q95"][ok] = dist["q"][0.05] * v, dist["q"][0.5] * v, dist["q"][0.95] * v
        out["es_long"][ok], out["es_short"][ok] = ex["long"]["es"], ex["short"]["es"]
        out["expected_shortfall"][ok] = ex["es_selected"]
        out["exposure"][ok], out["size"][ok], out["side"][ok] = ex["exposure"], ex["size"], ex["side"]
        status[ok] = ex["status"]
    side = np.nan_to_num(out["side"])
    est_cost = np.where(side < 0, c_short, c_long)
    frame = pd.DataFrame({"p_up": p_cal, "p_up_raw": p_raw, "p_up_calibrated": p_cal, **out, "cost_long": c_long, "cost_short": c_short,
                          "estimated_cost": est_cost, "cost_threshold": est_cost, "status": status, "vol": vv, "valid": ok}, index=bars.index)
    frame["target"] = np.nan_to_num(frame["exposure"].to_numpy())
    frame["side"] = np.nan_to_num(frame["side"].to_numpy())
    for kind in members:  # probabilités par modèle, utiles au suivi et à l'explication
        frame[f"p_cal_{kind}"] = cal[kind]
    return frame
