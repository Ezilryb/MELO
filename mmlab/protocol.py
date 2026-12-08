"""Politique du protocole de validation 0.4.0 : tous les seuils au même endroit, hachés avant tout résultat.

Ce qui change par rapport à la 0.3.0 : le protocole juge toujours UNE question — le modèle a-t-il un avantage mesurable, net de coûts,
sur des données jamais vues, plus grand que ce que le hasard et la multiplicité des essais peuvent produire ? — mais il ne décide plus
si le modèle EXISTE. Un modèle commun est toujours entraîné, conservé et utilisable pour information ; le protocole décide seulement
s'il est CONFIRMÉ (donc autorisé à produire une position simulée). Les seuils ci-dessous sont ceux de la 0.3.0, transposés à un panel :
les observations sont des DATES (les actifs d'un même jour ne sont pas indépendants), jamais des lignes (actif, date).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace

CODE_PROTOCOL_VERSION = "0.4.0"

STATUSES = ("PROMOTE", "KEEP_CHAMPION", "NO_CHAMPION", "INSUFFICIENT_EVIDENCE")

CRITERIA_LABELS = {
    "data_sufficient": "Données suffisantes (actifs, dates, observations effectives)",
    "discrimination": "Discrimination : AUC significativement au-dessus du hasard (test final)",
    "calibration": "Calibration : pas pire que la fréquence connue, erreur bornée, pente positive",
    "return_distribution": "Distribution des rendements : intervalle 5–95 % honnête, classement informatif",
    "net_sharpe": "Sharpe net de coûts positif et significatif",
    "dsr": "Sharpe déflaté (nombre d'essais journalisés) au-dessus du seuil",
    "beats_passive": "Bat le passif à risque ciblé (test apparié)",
    "beats_rule": "Bat la règle de tendance simple (test apparié)",
    "adverse_costs": "Sharpe encore positif avec des coûts doublés",
    "tail_risk": "Risque de queue : déficit attendu et drawdown bornés",
    "stability": "Stabilité : pas concentré sur un seul épisode",
    "looks": "Consultations répétées de la fenêtre finale : budget non épuisé",
}


@dataclass(frozen=True)
class ProtocolPolicy:
    # -- fenêtres -----------------------------------------------------------------------------------
    final_test_bars: int = 500  # longueur du test final verrouillé (dates communes à tous les actifs)
    n_folds: int = 5  # fenêtres d'évaluation glissantes (développement)
    cal_frac: float = 0.15  # part de la fenêtre d'ajustement réservée à la calibration
    wf_frac: float = 0.5  # part de la période de développement couverte par les plis
    embargo: int = 2  # marge supplémentaire (barres) entre la fin des étiquettes d'entraînement et la fenêtre suivante
    max_final_share: float = 0.3  # le test final ne dépasse pas cette part de l'histoire commune
    # -- suffisance des données -----------------------------------------------------------------------
    min_asset_bars: int = 160  # un actif de moins de barres ne participe pas (variables non calculables)
    min_dates: int = 400  # histoire commune minimale pour un découpage honnête
    min_assets: int = 5  # en dessous, le modèle « commun » est surtout un modèle de peu d'actifs : preuve limitée
    min_breadth_assets: int = 10  # à partir de ce nombre de marchés, l'avantage doit être réparti
    min_breadth_share: float = 0.55  # part minimale des marchés dont l'AUC dépasse 0,5 au test final
    min_dev_obs: int = 500
    min_test_obs: int = 250
    min_n_eff_test: int = 150  # dates effectives (autocorrélation corrigée)
    # -- niveaux et exigences ---------------------------------------------------------------------------
    alpha: float = 0.05
    screen_alpha: float = 0.2  # criblage large : décide seulement d'OUVRIR ou non le test final
    max_plausible_sharpe: float = 1.0
    power: float = 0.8
    min_auc_edge: float = 0.01
    ece_max: float = 0.08
    coverage_low: float = 0.8
    coverage_high: float = 0.97
    ic_alpha: float = 0.2
    dsr_min: float = 0.95
    min_positive_blocks: int = 3
    max_block_share: float = 0.6
    max_es_ratio: float = 1.5
    max_drawdown: float = 0.3
    max_looks: int = 12
    # -- statistique -----------------------------------------------------------------------------------
    n_boot: int = 1000
    dev_boot: int = 300
    mean_block: int = 10
    seed: int = 0
    # -- décision simulée (jamais d'ordre réel) --------------------------------------------------------------
    thr_mult: float = 1.0  # espérance requise = thr_mult × coût
    vol_target: float = 0.1  # volatilité annuelle visée par actif
    max_leverage: float = 1.0  # 1 = aucun levier
    es_budget: float = 0.02  # perte moyenne maximale (queue 5 %) d'une barre, en fraction du capital de l'actif
    # -- apprentissage ---------------------------------------------------------------------------------------
    nonregression_tol: float = 0.0005  # un nouveau modèle remplace l'actuel s'il n'est pas pire de plus que cette perte (log-loss)
    fast_mode: bool = False
    allow_final: bool = True  # False : séance INTERMÉDIAIRE (campagne) — apprend et mesure hors pli, mais ne consulte jamais la fenêtre finale
    learner: dict = field(default_factory=dict)  # surcharges de LearnerConfig

    @classmethod
    def fast(cls, **kw) -> "ProtocolPolicy":
        """Protocole allégé : moins de plis, moins de rounds, moins de rééchantillonnages. Mêmes critères, même rigueur logique, moins de précision."""
        base = dict(n_folds=3, n_boot=300, dev_boot=150, fast_mode=True)
        base.update(kw)
        return cls(**base)

    @classmethod
    def intermediate(cls, **kw) -> "ProtocolPolicy":
        """Séance de campagne en cours de route : protocole allégé et fenêtre finale NON consultée (elle est réservée à la séance finale)."""
        base = dict(n_folds=3, n_boot=300, dev_boot=150, fast_mode=True, allow_final=False)
        base.update(kw)
        return cls(**base)

    def as_dict(self) -> dict:
        return asdict(self)

    def policy_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]

    def with_(self, **kw) -> "ProtocolPolicy":
        return replace(self, **kw)

    def learner_config(self):
        from .learner import LearnerConfig

        base = LearnerConfig.fast() if self.fast_mode else LearnerConfig()
        return replace(base, **self.learner) if self.learner else base


INTRADAY_EXTRA_WARMUP = 140  # barres d'échauffement supplémentaires des variables à long terme (240 au lieu de 100) pour les bougies intrajournalières


def min_bars_for(market, policy: "ProtocolPolicy") -> int:
    """Barres minimales pour qu'un marché participe au modèle commun : l'échauffement des variables dépend de la durée de la barre."""
    return int(policy.min_asset_bars + (INTRADAY_EXTRA_WARMUP if float(getattr(market, "bar_hours", 24.0)) < 20 else 0))


def alpha_effective(policy: ProtocolPolicy, n_overlapping_looks: int, family: int = 1) -> float:
    """Correction des tests répétés : α / (1 + consultations chevauchantes) / taille de la famille d'hypothèses."""
    return policy.alpha / (1.0 + max(0, n_overlapping_looks)) / max(1, family)
