"""Moteur de prédiction : nouvelles données → modèle champion → probabilités → enregistrement.

C'est l'ENVIRONNEMENT DE PRÉDICTION. Il ne sait que lire : il charge le champion dans un registre ouvert en lecture
seule, calcule des probabilités sur les données les plus récentes et les inscrit dans le registre chaîné AVANT que
le résultat soit connu. Il n'importe volontairement ni l'entraînement, ni le réentraînement, ni la recherche
(un test vérifie cette séparation). Il ne peut donc pas « corriger » un modèle après coup.

De la probabilité à la position (même règle en validation et en production) :
    E = p·G − (1−p)·L   espérance d'une position longue, en unités de volatilité (G, L estimés à l'entraînement) ;
    espérance en rendement = E × volatilité ; on prend la position seulement si |espérance| > coût d'un côté × thr_mult
    (c'est la formule  E_net = pG − (1−p)L − C  de la feuille de route) ; la taille est ensuite ramenée à la
    volatilité visée, sans levier.

Un champion NON CONFIRMÉ par sa dernière validation (voir `retrain.py`) continue de produire ses probabilités, pour que le suivi
puisse mesurer s'il se rétablit, mais sa POSITION est forcée à plat : la position qu'il aurait prise reste enregistrée
(`position_model`) à titre d'information. Ne conserver que ce qui est statistiquement défendable, c'est aussi cesser de s'y fier.

Les prédictions sont des estimations PROBABILISTES. Aucune n'est une garantie.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import apply_vol_target
from .data import DataQualityError, Dataset, data_fingerprint
from .feature_engineering import LabelSpec, feature_matrix, model_key, schema_hash, valid_rows
from .bundle import SchemaMismatchError, score_bundle  # noqa: F401  (SchemaMismatchError réexportée)
from .markets import MarketSpec
from .model_registry import ModelRegistry
from .registry import PaperLedger

DISCLAIMER = "Estimation probabiliste produite en simulation ; aucune garantie de résultat."


def _utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def score_frame(artifact: dict, bars: pd.DataFrame, market: MarketSpec) -> pd.DataFrame:
    """Probabilités, espérances et positions pour CHAQUE barre de décision (calcul causal, vectorisé).

    La validation (`evaluate.py`) appelle cette fonction : elle évalue donc le modèle par le chemin exact que la
    production emprunte, sans second code à maintenir ni décalage possible.
    """
    if artifact.get("schema_version") == 2:  # bundle 0.3.0 : calibration, distribution, risque
        return score_bundle(artifact, bars, market)
    cols = list(artifact["feature_columns"])
    label = LabelSpec(**artifact["label"])
    if schema_hash(cols, label) != artifact["schema_hash"]:
        raise SchemaMismatchError("artefact incohérent : le schéma enregistré ne correspond pas à ses colonnes")
    try:
        X, vol = feature_matrix(bars, market, cols)
    except KeyError as exc:
        raise SchemaMismatchError(str(exc)) from exc

    ok = valid_rows(X) & vol.notna().to_numpy() & (vol.to_numpy(float) > 0)
    p = np.full(len(bars), np.nan)
    if ok.any():
        p[ok] = artifact["estimator"].predict_proba(X.to_numpy(float)[ok])[:, 1]
    gain, loss = artifact["gain_z"], artifact["loss_z"]
    expected = pd.Series(p * gain - (1.0 - p) * loss, index=bars.index) * vol  # rendement espéré (fraction) sur l'horizon
    dec = artifact["decision"]
    thr = dec["thr_mult"] * market.trade_cost_rate(bars)
    side = pd.Series(np.where(expected > thr, 1.0, np.where(expected < -thr, -1.0, 0.0)), index=bars.index)
    side[~ok] = 0.0
    if not market.allow_short:  # même règle que le simulateur d'exécution
        side = side.clip(lower=0.0)
    target = apply_vol_target(side, vol, market.periods_per_year, dec["vol_target"], dec["max_leverage"])
    return pd.DataFrame({"p_up": p, "expected_return": expected, "cost_threshold": thr, "side": side,
                         "target": target, "vol": vol, "valid": ok}, index=bars.index)


class PredictionEngine:
    """Produit et enregistre les prédictions du champion. Le registre de modèles DOIT être en lecture seule."""

    def __init__(self, registry: ModelRegistry, ledger: PaperLedger, flat_when_unconfirmed: bool = True):
        if not registry.readonly:
            raise ValueError("l'environnement de prédiction exige un registre de modèles ouvert en lecture seule")
        self.registry, self.ledger, self.flat_when_unconfirmed = registry, ledger, flat_when_unconfirmed
        self._artifacts: dict[str, dict] = {}
        self._seen: dict[str, dict[str, str]] = {}

    def _artifact(self, version_id: str) -> dict:
        if version_id not in self._artifacts:
            self._artifacts[version_id] = self.registry.load(version_id)  # empreinte SHA-256 vérifiée
        return self._artifacts[version_id]

    def _recorded(self, key: str) -> dict[str, str]:
        if key not in self._seen:
            frame = self.ledger.frame("prediction", key)
            self._seen[key] = dict(zip(frame["asof"], frame["hash"])) if len(frame) else {}
        return self._seen[key]

    def predict(self, dataset: Dataset, key: str, asof=None, record: bool = True) -> dict:
        """Prédiction pour la dernière barre disponible à `asof` (par défaut : la dernière barre du jeu de données).

        Seules les données jusqu'à `asof` sont utilisées. Une prédiction déjà enregistrée pour la même barre n'est
        jamais dupliquée ni modifiée (une exécution répétée est sans effet).
        """
        champion = self.registry.champion(key)
        if champion is None:
            return {"status": "no_champion", "key": key,
                    "message": "aucun modèle n'a franchi la validation pour cette famille : aucune prédiction émise"}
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
        if ts in seen:
            return {**base, "status": "already_recorded", "hash": seen[ts]}

        p = float(last["p_up"])
        confirmed = bool(champion["confirmed"])
        flat = (not confirmed) and self.flat_when_unconfirmed
        rec = {
            **base, "symbol": dataset.symbol, "market": dataset.market.name, "horizon": label.horizon,
            "delay_bars": label.delay_bars, "exec_price": label.exec_price,
            "p_up": p, "p_down": 1.0 - p, "expected_return": float(last["expected_return"]), "cost_threshold": float(last["cost_threshold"]),
            "side": 0.0 if flat else float(last["side"]), "position": 0.0 if flat else float(last["target"]),
            "side_model": float(last["side"]), "position_model": float(last["target"]), "position_forced_flat": flat,
            "base_rate": float(art["base_rate"]), "model_confirmed": confirmed,
            "schema_hash": art["schema_hash"], "data_hash": data_fingerprint(bars)[:16], "disclaimer": DISCLAIMER,
        }
        if art.get("schema_version") == 2:
            rec.update(_extended_fields(art, champion, last, bars, label, dataset, ts, confirmed, flat))
        out = {**rec, "status": "ok"}
        if not confirmed:
            out["warning"] = ("le champion n'a pas été confirmé par la dernière validation : " +
                              ("position forcée à plat (la probabilité reste enregistrée pour le suivi)" if flat else "prédiction à interpréter avec prudence"))
        if record:
            out["hash"] = self.ledger.record_prediction(key, rec)
            seen[ts] = out["hash"]
        return out


def _extended_fields(art: dict, champion: dict, last: pd.Series, bars: pd.DataFrame, label: LabelSpec, dataset: Dataset, ts: str,
                     confirmed: bool, flat: bool) -> dict:
    """Champs du schéma de prédiction 0.3.0 : tout ce qu'il faut pour retrouver et juger une prédiction a posteriori."""
    spacing = pd.Series(bars.index).diff().median() if len(bars) > 2 else pd.Timedelta(days=1)
    due = pd.Timestamp(ts) + (label.delay_bars + label.horizon) * spacing  # ESTIMATION : le calendrier futur n'est pas connu
    status = str(last["status"])
    if not confirmed:
        status = "NO_CONFIRMED_EDGE"
    exposure = 0.0 if flat else float(last["exposure"])
    return {
        "asof_utc": ts, "instrument": dataset.symbol, "model_id": champion["version_id"], "model_hash": champion.get("artifact_sha256", ""),
        "feature_schema_version": art["schema_hash"], "data_snapshot_hash": data_fingerprint(bars)[:16],
        "protocol_hash": art.get("protocol_hash", ""), "contract_hash": art.get("contract_hash", ""),
        "p_up_raw": float(last["p_up_raw"]), "p_up_calibrated": float(last["p_up_calibrated"]),
        "expected_return_interval": [float(last["q05"]), float(last["q95"])], "expected_shortfall": float(last["expected_shortfall"]),
        "expected_shortfall_long": float(last["es_long"]), "expected_shortfall_short": float(last["es_short"]),
        "estimated_cost": float(last["estimated_cost"]), "simulated_exposure": exposure, "decision_status": status,
        "outcome_due_utc": due.isoformat(), "outcome_due_is_estimate": True,
    }
