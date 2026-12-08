"""Verdict local : tout ce qui est affiché comme résultat est calculé ICI, de façon déterministe, à partir de la sortie du modèle.

Mistral relit et met en forme (voir `mistral.py`) ; il ne décide d'aucun verdict et ne peut modifier aucun chiffre : sa phrase est
rejetée si elle ne contient pas à l'identique les valeurs ci-dessous (`facts`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

DECISION_TEXT = {
    "SIMULATED_LONG": "position simulée longue (à l'achat)",
    "SIMULATED_SHORT": "position simulée courte (à la vente)",
    "SIMULATED_LONG_RISK_CAPPED": "position simulée longue, taille limitée par le risque",
    "SIMULATED_SHORT_RISK_CAPPED": "position simulée courte, taille limitée par le risque",
    "FLAT_NO_EDGE_AFTER_COSTS": "pas de position : l'espérance ne dépasse pas les coûts",
    "NO_CONFIRMED_EDGE": "pas de position : aucun avantage confirmé par la dernière validation",
    "INSUFFICIENT_HISTORY": "pas de position : historique insuffisant",
}
STUDY_TEXT = {
    "PROMOTE": "modèle promu : tous les critères satisfaits",
    "KEEP_CHAMPION": "champion conservé",
    "NO_CHAMPION": "aucun champion",
    "INSUFFICIENT_EVIDENCE": "preuves insuffisantes",
}
STALE_DAYS = 3


def fr_pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f} %".replace(".", ",")


def fr_signed_pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:+.{digits}f} %".replace(".", ",")


def fr_date(iso: str) -> str:
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).strftime("%d/%m/%Y")
    except ValueError:
        return str(iso)[:10]


@dataclass
class Verdict:
    kind: str  # prediction | no_champion | insufficient_history | error
    direction: str  # up | down | flat | none
    headline: str
    phrase: str
    facts: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    figures: list[tuple[str, str]] = field(default_factory=list)
    payload: dict = field(default_factory=dict)  # sous-ensemble des chiffres transmis à Mistral

    def to_dict(self) -> dict:
        return asdict(self)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def build_verdict(pred: dict, symbol: str, profile_name: str, audit: dict | None = None, now: datetime | None = None) -> Verdict:
    """`pred` : résultat de la commande `predict` du pont. `audit` : résultat de `import` (verdict d'audit des données)."""
    now = now or _now()
    status = pred.get("status")
    last = pred.get("last_study") or {}
    study_status = last.get("status")
    warnings: list[str] = []
    if audit and audit.get("verdict") == "UTILISABLE_AVEC_RESERVES":
        warnings.append(f"Données utilisables avec {len(audit.get('reserves', []))} réserve(s) d'audit.")
    if audit and audit.get("verdict") == "SYNTHETIQUE":
        warnings.append("Données SYNTHÉTIQUES : le résultat ne prouve rien sur un marché réel.")

    if status == "no_champion":
        tail = f" Dernière étude : {STUDY_TEXT.get(study_status, study_status)}." if study_status else " Aucune étude n'a encore été menée pour ce marché."
        phrase = f"{symbol} ({profile_name}) : aucune prédiction émise, aucun modèle n'a franchi la validation pour ce marché.{tail}"
        return Verdict("no_champion", "none", "Aucune prédiction possible", phrase, [symbol], warnings,
                       payload={"symbol": symbol, "model": profile_name, "status": "no_champion", "last_study_status": study_status})
    if status == "insufficient_history":
        phrase = f"{symbol} ({profile_name}) : historique insuffisant à cette date, aucune prédiction émise."
        return Verdict("insufficient_history", "none", "Historique insuffisant", phrase, [symbol], warnings,
                       payload={"symbol": symbol, "model": profile_name, "status": status})
    if status != "ok":
        return Verdict("error", "none", "Résultat inattendu", f"{symbol} ({profile_name}) : réponse inattendue du modèle (statut « {status} »).", [symbol], warnings,
                       [f"statut de prédiction inconnu : {status}"], payload={"symbol": symbol, "status": status})

    p_up = float(pred["p_up_calibrated"] if pred.get("p_up_calibrated") is not None else pred["p_up"])
    exp = float(pred["expected_return"])
    q05, q95 = (pred.get("expected_return_interval") or [None, None])[:2]
    dstat = str(pred.get("decision_status") or "")
    asof = pred.get("asof_utc") or pred.get("asof") or ""
    h = int(pred.get("horizon") or 1)
    direction = "up" if "LONG" in dstat else "down" if "SHORT" in dstat else "flat"
    decision = DECISION_TEXT.get(dstat, dstat or "décision indisponible")
    interval = f" (5–95 % : {fr_signed_pct(q05)} à {fr_signed_pct(q95)})" if q05 is not None and q95 is not None else ""
    date_s, p_s = fr_date(asof), fr_pct(p_up)
    phrase = (f"{symbol} ({profile_name}), données au {date_s} : probabilité de hausse {p_s} sur {h} jour(s). "
              f"Décision simulée : {decision}. Rendement attendu {fr_signed_pct(exp)}{interval}.")
    head = {"up": "Hausse probable", "down": "Baisse probable", "flat": "Pas d'avantage exploitable"}[direction]
    errors: list[str] = []
    if not pred.get("model_confirmed", True):
        warnings.append("Le champion n'est pas confirmé par sa dernière validation : position forcée à plat, probabilité donnée pour information.")
    try:
        age = (now - datetime.fromisoformat(str(asof).replace("Z", "+00:00"))).days
        if age > STALE_DAYS:
            warnings.append(f"Les données s'arrêtent au {date_s} ({age} jours) : elles ne sont pas à jour.")
    except ValueError:
        errors.append("date de la dernière barre illisible")
    if not (0.0 <= p_up <= 1.0):
        errors.append(f"probabilité hors de [0 ; 1] : {p_up}")
    if study_status and study_status != "PROMOTE":
        warnings.append(f"Dernière étude : {STUDY_TEXT.get(study_status, study_status)}.")
    figures = [("Probabilité de hausse", p_s), ("Rendement attendu", fr_signed_pct(exp)), ("Décision simulée", decision)]
    if q05 is not None and q95 is not None:
        figures.append(("Intervalle 5–95 %", f"{fr_signed_pct(q05)} à {fr_signed_pct(q95)}"))
    if pred.get("simulated_exposure") is not None:
        figures.append(("Exposition simulée", fr_pct(float(pred["simulated_exposure"]))))
    if pred.get("estimated_cost") is not None:
        figures.append(("Coût estimé", fr_pct(float(pred["estimated_cost"]), 3)))
    payload = {"symbol": symbol, "model": profile_name, "status": "ok", "date_donnees": date_s, "p_hausse": p_s, "horizon_jours": h, "decision_code": dstat,
               "decision": decision, "rendement_attendu": fr_signed_pct(exp), "intervalle_5_95": [fr_signed_pct(q05), fr_signed_pct(q95)] if q05 is not None else None,
               "champion_confirme": bool(pred.get("model_confirmed", True)), "derniere_etude": study_status, "avertissements": warnings}
    return Verdict("prediction", direction, head, phrase, [symbol, date_s, p_s, decision], warnings, errors, figures, payload)
