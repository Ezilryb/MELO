"""Moteur de prédiction : nouvelles données → modèle commun → probabilités → enregistrement.

ENVIRONNEMENT DE PRÉDICTION : il ne sait que lire. Il charge le modèle courant dans un registre ouvert en lecture seule, calcule les
probabilités sur les données les plus récentes de L'ACTIF DEMANDÉ et les inscrit dans le registre chaîné AVANT que le résultat soit
connu. Il n'importe volontairement ni l'entraînement ni la recherche : il ne peut pas « corriger » un modèle après coup.

Le modèle est COMMUN à une classe d'actifs : la prédiction d'un actif n'utilise que SES propres bougies (variables normalisées par sa
propre volatilité). Un actif jamais vu à l'entraînement peut donc être évalué, avec la réserve évidente que le modèle ne l'a pas appris.

Un modèle NON CONFIRMÉ par la dernière validation (aucun avantage démontré) produit quand même sa probabilité calibrée, son rendement
attendu et son intervalle — pour information, et pour que le suivi mesure s'il se rétablit —, mais sa POSITION simulée est forcée à plat.
Sans signal, la probabilité calibrée reste près de la fréquence de hausse : c'est la réponse honnête, pas une panne.

Les prédictions sont des estimations PROBABILISTES. Aucune n'est une garantie.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DataQualityError, Dataset, data_fingerprint
from .evidence import DecisionParams, decide
from .feature_engineering import compute_features, model_key, schema_hash, valid_rows
from .labeling import LabelSpec
from .markets import MarketSpec
from .model_registry import ModelRegistry
from .registry import PaperLedger

DISCLAIMER = "Estimation probabiliste produite en simulation ; aucune garantie de résultat."


class SchemaMismatchError(RuntimeError):
    """L'artefact ne correspond pas au schéma de variables attendu."""


def _utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def score_frame(artifact: dict, bars: pd.DataFrame, market: MarketSpec) -> pd.DataFrame:
    """Probabilités, espérances, intervalles et décisions pour CHAQUE barre (calcul causal, vectorisé).

    La validation et la production passent par cette même fonction : un seul code, aucun décalage possible entre les deux.
    """
    cols = list(artifact["feature_columns"])
    label = LabelSpec(**artifact["label"])
    if schema_hash(cols, label) != artifact["schema_hash"]:
        raise SchemaMismatchError("artefact incohérent : le schéma enregistré ne correspond pas à ses colonnes")
    X, sig = compute_features(bars, market)
    if list(X.columns) != cols:
        raise SchemaMismatchError("les variables calculées ne correspondent pas à celles de l'artefact (version du code différente)")
    ok = valid_rows(X, sig)
    n = len(bars)
    nan = lambda: np.full(n, np.nan)  # noqa: E731
    p_raw, p_cal, s_hat = nan(), nan(), nan()
    if ok.any():
        pr = artifact["model"].predict(X.to_numpy(float)[ok])
        sel = artifact["selected"]
        p_raw[ok], p_cal[ok], s_hat[ok] = pr["raw"][sel], pr["cal"][sel], pr["s_hat"]
    prm = DecisionParams(**artifact["decision_params"])
    sig_v = sig.to_numpy(float)
    cost = market.trade_cost_rate(bars).to_numpy(float)
    pc = np.where(ok, p_cal, 0.5)
    dec = decide(pc, np.where(ok, s_hat, 1.0), np.where(ok, sig_v, 1.0), cost, prm)
    scale = np.where(ok, sig_v * s_hat, np.nan)
    side = np.where(ok, dec["side"], 0.0)
    pos = np.where(ok, dec["pos"], 0.0)
    es_long, es_short = -prm.es_lo_u * scale, prm.es_hi_u * scale
    status = np.where(~ok, "INSUFFICIENT_HISTORY", np.where(side > 0, np.where(dec["capped"], "SIMULATED_LONG_RISK_CAPPED", "SIMULATED_LONG"),
                                                              np.where(side < 0, np.where(dec["capped"], "SIMULATED_SHORT_RISK_CAPPED", "SIMULATED_SHORT"), "FLAT_NO_EDGE_AFTER_COSTS")))
    return pd.DataFrame({
        "p_up": p_cal, "p_up_raw": p_raw, "p_up_calibrated": p_cal,
        "expected_return": np.where(ok, dec["E"], np.nan), "q05": prm.q05_u * scale, "q95": prm.q95_u * scale,
        "expected_shortfall": np.where(side < 0, es_short, es_long), "es_long": es_long, "es_short": es_short,
        "cost_threshold": prm.thr_mult * cost, "side": side, "target": pos, "exposure": np.abs(pos), "estimated_cost": np.abs(pos) * 2.0 * cost,
        "vol": sig_v, "vol_forecast": scale, "valid": ok, "status": status,
    }, index=bars.index)


class PredictionEngine:
    """Produit et enregistre les prédictions du modèle courant. Le registre de modèles DOIT être en lecture seule."""

    def __init__(self, registry: ModelRegistry, ledger: PaperLedger, flat_when_unconfirmed: bool = True):
        if not registry.readonly:
            raise ValueError("l'environnement de prédiction exige un registre de modèles ouvert en lecture seule")
        self.registry, self.ledger, self.flat_when_unconfirmed = registry, ledger, flat_when_unconfirmed
        self._artifacts: dict[str, dict] = {}
        self._seen: dict[str, dict] = {}

    def _artifact(self, version_id: str) -> dict:
        if version_id not in self._artifacts:
            self._artifacts[version_id] = self.registry.load(version_id)  # empreinte SHA-256 vérifiée
        return self._artifacts[version_id]

    def _recorded(self, key: str) -> dict:
        """(symbole, barre) → empreinte : le modèle est commun, la même barre peut exister pour plusieurs actifs."""
        if key not in self._seen:
            frame = self.ledger.frame("prediction", key)
            self._seen[key] = ({(s, a): h for s, a, h in zip(frame["symbol"], frame["asof"], frame["hash"])} if len(frame) and "symbol" in frame and "asof" in frame else {})
        return self._seen[key]

    def predict(self, dataset: Dataset, key: str, asof=None, record: bool = True) -> dict:
        champion = self.registry.champion(key)
        if champion is None:
            return {"status": "no_champion", "key": key, "message": "aucun modèle n'a été entraîné pour cette famille : aucune prédiction émise"}
        if not dataset.quality.ok:
            raise DataQualityError(f"{dataset.symbol} : {dataset.quality.summary()}")
        art = self._artifact(champion["version_id"])
        label = LabelSpec(**art["label"])
        if model_key(dataset.market.name, dataset.symbol, label) != key:
            raise ValueError(f"jeu de données {dataset.market.name}:{dataset.symbol} incompatible avec la famille {key}")
        bars = dataset.bars if asof is None else dataset.bars[dataset.bars.index <= _utc(asof)]
        if len(bars) == 0:
            raise ValueError("aucune donnée disponible à cette date")
        last = score_frame(art, bars, dataset.market).iloc[-1]
        ts = pd.Timestamp(bars.index[-1]).isoformat()
        base = {"key": key, "model_version": champion["version_id"], "asof": ts}
        if not bool(last["valid"]):
            return {**base, "status": "insufficient_history", "message": "variables indisponibles à cette date (historique trop court)"}
        seen = self._recorded(key)
        if (dataset.symbol, ts) in seen:
            return {**base, "status": "already_recorded", "hash": seen[(dataset.symbol, ts)]}
        p = float(last["p_up_calibrated"])
        members = set(art.get("universe") or [])
        member = (not members) or dataset.symbol in members  # un marché que le modèle n'a ni appris ni validé n'est jamais « confirmé »
        confirmed = bool(champion["confirmed"]) and member
        flat = (not confirmed) and self.flat_when_unconfirmed
        spacing = pd.Series(bars.index).diff().median() if len(bars) > 2 else pd.Timedelta(days=1)
        due = pd.Timestamp(ts) + (label.delay_bars + label.horizon) * spacing  # ESTIMATION : le calendrier futur n'est pas connu
        dstat = "NO_CONFIRMED_EDGE" if not confirmed else str(last["status"])
        rec = {
            **base, "symbol": dataset.symbol, "market": dataset.market.name, "horizon": label.horizon, "delay_bars": label.delay_bars, "exec_price": label.exec_price,
            "p_up": p, "p_down": 1.0 - p, "expected_return": float(last["expected_return"]), "cost_threshold": float(last["cost_threshold"]),
            "side": 0.0 if flat else float(last["side"]), "position": 0.0 if flat else float(last["target"]),
            "side_model": float(last["side"]), "position_model": float(last["target"]), "position_forced_flat": flat,
            "base_rate": float(art["base_rate"]), "model_confirmed": confirmed, "schema_hash": art["schema_hash"], "data_hash": data_fingerprint(bars)[:16], "disclaimer": DISCLAIMER,
            "asof_utc": ts, "instrument": dataset.symbol, "model_id": champion["version_id"], "model_hash": champion.get("artifact_sha256", ""),
            "feature_schema_version": art["schema_hash"], "data_snapshot_hash": data_fingerprint(bars)[:16], "protocol_hash": art.get("protocol_hash", ""), "contract_hash": art.get("contract_hash", ""),
            "p_up_raw": float(last["p_up_raw"]), "p_up_calibrated": p, "expected_return_interval": [float(last["q05"]), float(last["q95"])],
            "expected_shortfall": float(last["expected_shortfall"]), "expected_shortfall_long": float(last["es_long"]), "expected_shortfall_short": float(last["es_short"]),
            "estimated_cost": float(last["estimated_cost"]), "simulated_exposure": 0.0 if flat else float(last["exposure"]), "decision_status": dstat,
            "outcome_due_utc": due.isoformat(), "outcome_due_is_estimate": True,
            "universe_member": member, "model_kind": "commun", "selected_head": art["selected"], "universe_size": int(art.get("universe_size", 0)), "trained_through": art.get("trained_through"),
            "volatility_forecast": float(last["vol_forecast"]),
        }
        out = {**rec, "status": "ok"}
        if not member:
            out["warning"] = (f"{dataset.symbol} n'a pas participé à l'entraînement ni à la validation du modèle commun : prédiction donnée pour information, position forcée à plat"
                              if flat else f"{dataset.symbol} n'a pas participé à l'entraînement ni à la validation du modèle commun")
        elif not confirmed:
            out["warning"] = ("le modèle n'a pas été confirmé par sa dernière validation : " +
                              ("position forcée à plat (la probabilité reste enregistrée pour le suivi)" if flat else "prédiction à interpréter avec prudence"))
        if record:
            out["hash"] = self.ledger.record_prediction(key, rec)
            seen[(dataset.symbol, ts)] = out["hash"]
        return out
