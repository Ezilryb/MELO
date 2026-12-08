"""Réentraînement : nouvelles données → nouvelle version → MÊME validation → remplacement seulement si elle est meilleure.

Un cycle se déroule ainsi :
  1. échéance : périodique (`refit_years`) ou demandée par le suivi (alerte), sans jamais re-tester deux fois la même
     fenêtre sans que cela soit compté comme un essai de plus ;
  2. pré-enregistrement du cycle (spécifications, fenêtres, seuils) dans le journal AVANT de regarder un résultat ;
  3. entraînement des candidats sur les données antérieures à la fenêtre de validation, jamais sur la fenêtre elle-même ;
  4. validation de TOUS les candidats ET re-validation du champion en place, sur la même fenêtre, avec les mêmes critères
     (`evaluate.py`) ;
  5. décision : un candidat n'est promu que s'il franchit tous les critères, y compris celui de battre le champion
     confirmé. Sinon le champion reste en place, et il est marqué « non confirmé » s'il échoue lui-même à la validation.

Compromis assumé : le modèle déployé n'a pas vu la fenêtre de validation (les `val_years` dernières années). C'est le prix
pour que ce qui est validé soit exactement ce qui est utilisé ; la fenêtre sera incluse dans l'entraînement du cycle suivant.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import pandas as pd

from .data import Dataset
from .evaluate import VALID, ValidationPolicy, evaluate_models
from .feature_engineering import LabelSpec, model_key
from .model_registry import ModelRegistry
from .registry import canonical_json, to_jsonable
from .train import InsufficientDataError, ModelSpec, train_model


@dataclass(frozen=True)
class RetrainPolicy:
    """Règles du cycle, fixées avant d'observer les résultats. Les durées sont en années de barres du marché."""

    specs: tuple = (ModelSpec("logit"), ModelSpec("gbm"))  # candidats essayés à chaque cycle
    val_years: float = 2.0  # fenêtre de validation, jamais utilisée pour entraîner les candidats
    min_val_years: float = 1.0  # en dessous, aucune validation n'est tentée
    refit_years: float = 0.5  # réentraînement périodique
    min_gap_years: float = 0.25  # délai minimal entre deux cycles, même en cas d'alerte persistante (un trimestre)
    validation: ValidationPolicy = ValidationPolicy()

    def __post_init__(self):
        if not self.specs:
            raise ValueError("au moins une spécification de modèle est nécessaire")
        labels = {s.label() for s in self.specs}
        if len(labels) != 1:
            raise ValueError("toutes les spécifications d'une famille doivent partager horizon, délai et prix d'exécution")

    def label(self) -> LabelSpec:
        return self.specs[0].label()


def policy_key(dataset: Dataset, policy: RetrainPolicy) -> str:
    return model_key(dataset.market.name, dataset.symbol, policy.label())


def _last_cycle_bars(registry: ModelRegistry, key: str) -> int | None:
    done = [e for e in registry.events(key) if e["event"] == "cycle_completed"]
    return int(done[-1]["detail"]["n_bars"]) if done else None


def cycle_due(registry: ModelRegistry, dataset: Dataset, policy: RetrainPolicy, health: dict | None = None, force: bool = False) -> tuple[bool, str]:
    """Faut-il lancer un cycle maintenant ? (échéance périodique, ou alerte du suivi après un délai minimal)."""
    if force:
        return True, "cycle demandé explicitement"
    key, n, ppy = policy_key(dataset, policy), len(dataset.bars), dataset.market.periods_per_year
    last = _last_cycle_bars(registry, key)
    if last is None:
        return True, "premier cycle : construction du modèle initial"
    gap = n - last
    if gap >= round(policy.refit_years * ppy):
        return True, f"échéance périodique ({gap} nouvelles barres depuis le dernier cycle)"
    if health and health.get("should_retrain") and gap >= round(policy.min_gap_years * ppy):
        return True, f"alerte du suivi ({health.get('status')}) et {gap} nouvelles barres"
    return False, f"pas d'échéance ({gap} nouvelles barres depuis le dernier cycle)"


def run_cycle(registry: ModelRegistry, dataset: Dataset, policy: RetrainPolicy | None = None, health: dict | None = None,
              force: bool = False) -> dict:
    """Exécute un cycle d'entraînement / validation / décision et retourne son compte rendu (JSON)."""
    policy = policy or RetrainPolicy()
    if registry.readonly:
        raise ValueError("le réentraînement exige un registre de modèles en écriture (environnement de validation)")
    key, n, ppy = policy_key(dataset, policy), len(dataset.bars), dataset.market.periods_per_year
    due, why = cycle_due(registry, dataset, policy, health, force)
    if not due:
        return {"key": key, "decision": "not_due", "reason": why, "n_bars": n}

    champion = registry.champion(key)
    champ_id = champion["version_id"] if champion else None
    val_len, min_val = round(policy.val_years * ppy), round(policy.min_val_years * ppy)
    v0 = n - val_len
    if champion is not None:  # la fenêtre doit être postérieure à l'entraînement du champion, sinon la comparaison le favorise
        v0 = max(v0, int(champion["meta_json"]["cutoff_pos"]) + 1)
    if n - v0 < min_val:
        registry.log_event(key, "cycle_skipped", {"n_bars": n, "reason": "fenêtre de validation indépendante trop courte"})
        return {"key": key, "decision": "skipped", "reason": f"fenêtre de validation indépendante trop courte ({n - v0} barres < {min_val})", "n_bars": n}

    w_start, w_end = pd.Timestamp(dataset.bars.index[v0]).isoformat(), pd.Timestamp(dataset.bars.index[-1]).isoformat()
    config = {"policy": to_jsonable(asdict(policy)), "window": [w_start, w_end], "n_bars": n, "champion": champ_id, "reason": why}
    registry.log_event(key, "cycle_started", {**config, "config_hash": hashlib.sha256(canonical_json(config).encode()).hexdigest()[:16]})

    cand: dict[str, dict] = {}
    skipped_specs = []
    for spec in policy.specs:
        try:
            artifact, report = train_model(dataset, spec, cutoff_pos=v0 - 1)
        except InsufficientDataError as exc:
            skipped_specs.append({"kind": spec.kind, "reason": str(exc)})
            continue
        report["built_at_n_bars"], report["window_start"], report["window_end"] = n, w_start, w_end
        cand[registry.register(artifact, report)] = artifact
    if not cand:
        registry.log_event(key, "cycle_completed", {"n_bars": n, "decision": "no_candidate", "skipped_specs": skipped_specs})
        return {"key": key, "decision": "no_candidate", "reason": "aucun modèle n'a pu être entraîné", "skipped_specs": skipped_specs, "n_bars": n}

    to_eval = dict(cand)
    if champion is not None:
        to_eval[champ_id] = registry.load(champ_id)
    prior = registry.evaluations(key, w_start, w_end)
    reports = evaluate_models(to_eval, dataset, v0, policy.validation, champion_id=champ_id, prior_evaluations=prior)
    for vid, rep in reports.items():
        registry.record_evaluation(key, vid, w_start, w_end, rep["sharpe"]["sr_bar"], rep["n_obs"])
        if vid == champ_id:
            registry.set_revalidation(vid, rep)  # la validation de promotion reste la référence du suivi
        else:
            registry.set_validation(vid, rep, parent=champ_id)
    if champion is not None:
        registry.log_event(key, "revalidated", {"verdict": reports[champ_id]["verdict"], "failed": reports[champ_id]["failed"], "window": [w_start, w_end]}, champ_id)

    valid = [v for v in cand if reports[v]["verdict"] == VALID]
    champ_ok = champion is not None and reports[champ_id]["verdict"] == VALID
    if valid:
        best = max(valid, key=lambda v: (reports[v]["dsr"], reports[v]["sharpe"]["value"]))
        registry.promote(best, reason=f"validé sur {w_start[:10]} → {w_end[:10]} (DSR {reports[best]['dsr']:.3f})")
        for v in cand:
            if v == best:
                continue
            if v in valid:
                registry.archive(v, f"validé mais non retenu : DSR inférieur à {best}")
            else:
                registry.reject(v, f"échecs de validation : {reports[v]['failed']}")
        decision, after = "promoted", best
        reason = "nouveau champion" + (f" ({champ_id} remplacé)" if champion else " (premier champion)")
    else:
        for v in cand:
            registry.reject(v, f"échecs de validation : {reports[v]['failed']}")
        if champion is not None:
            registry.set_confirmation(champ_id, champ_ok, {"window": [w_start, w_end], "failed": reports[champ_id]["failed"]})
            decision = "kept_confirmed" if champ_ok else "kept_unconfirmed"
            reason = ("aucun candidat ne passe la validation ; le champion reste en place et reste confirmé" if champ_ok
                      else "aucun candidat ne passe la validation ET le champion échoue à la re-validation : il est conservé mais non confirmé")
        else:
            decision, reason = "no_champion", "aucun candidat ne franchit la validation : aucun modèle n'est déployé"
        after = champ_id
    registry.log_event(key, "cycle_completed", {"n_bars": n, "decision": decision, "champion_after": after, "window": [w_start, w_end]})
    return to_jsonable({
        "key": key, "decision": decision, "reason": reason, "cycle_reason": why, "n_bars": n, "window": [w_start, w_end],
        "champion_before": champ_id, "champion_after": after, "skipped_specs": skipped_specs,
        "champion_revalidation": ({k: reports[champ_id][k] for k in ("verdict", "failed")} | {"sharpe": reports[champ_id]["sharpe"]["value"],
                                   "auc": reports[champ_id]["auc_test"]["auc"]}) if champion is not None else None,
        "candidates": {v: {"kind": cand[v]["kind"], "params": cand[v]["params"], "verdict": reports[v]["verdict"], "failed": reports[v]["failed"],
                           "dsr": reports[v]["dsr"], "sharpe": reports[v]["sharpe"]["value"], "auc": reports[v]["auc_test"]["auc"]} for v in cand},
        "reports": reports,
    })
