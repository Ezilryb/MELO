"""Contrat de prédiction versionné et intervalles de labels.

Avant d'entraîner quoi que ce soit, on écrit CE QUE le modèle prédit, À QUEL INSTANT, avec QUELLES informations, et comment
le résultat est mesuré. Ce contrat est haché : toute modification change son empreinte, donc la version du protocole, et
interdit de réutiliser un test final déjà consulté (voir `validation.LockedTest`).

Chronologie d'une observation i (barres quotidiennes ; tout est exprimé en POSITIONS de barres) :

    clôture de la barre i      →  instant de décision : seules les informations disponibles jusque-là sont utilisables
    barre i + délai            →  entrée simulée (au plus tôt la barre suivante : délai >= 1 est imposé)
    barre i + délai + horizon  →  sortie simulée ; le label n'est CONNU qu'à partir de cet instant

L'intervalle d'un label est donc [i + délai, i + délai + horizon]. Deux observations dont les intervalles se recouvrent
ne sont pas indépendantes : on ne peut pas entraîner sur l'une et valider sur l'autre sans purge.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from .feature_engineering import LabelSpec

CONTRACT_SCHEMA_VERSION = "1"
TARGETS = ("direction", "return", "quantiles", "distribution")


@dataclass(frozen=True)
class PredictionContract:
    """Spécification complète et versionnée d'un problème de prédiction pour un marché et un horizon."""

    market: str
    instrument: str = ""  # vide : contrat valable pour tout instrument du marché
    horizon: int = 1  # barres entre l'entrée et la sortie simulées
    delay_bars: int = 1  # barres entre la décision (clôture) et l'entrée simulée ; >= 1 imposé
    exec_price: str = "open"  # prix d'entrée ET de sortie simulés
    target: str = "distribution"  # direction | return | quantiles | distribution
    quantiles: tuple = (0.05, 0.5, 0.95)
    decision_time: str = "bar_close"  # la décision utilise les barres TERMINÉES jusqu'à la clôture de i
    features_known_at: str = "bar_close"  # les variables sont connues à la clôture de la barre de décision
    feature_lag_bars: int = 0  # retard supplémentaire imposé à toute variable (disponibilité différée)
    cost_rule: str = "cost_models:base"  # scénario de coûts débité à l'entrée et à la sortie
    non_trading_days: str = "skip"  # jours non cotés : aucune observation ; la barre suivante cotée sert d'entrée/sortie
    missing_observations: str = "drop_row"  # variable manquante : la ligne est écartée, jamais comblée avec le futur
    version: str = CONTRACT_SCHEMA_VERSION

    def __post_init__(self):
        if self.target not in TARGETS:
            raise ValueError(f"target doit valoir l'un de {TARGETS}")
        if self.feature_lag_bars < 0:
            raise ValueError("feature_lag_bars doit être >= 0")
        for q in self.quantiles:
            if not 0.0 < q < 1.0:
                raise ValueError("les quantiles doivent être dans ]0, 1[")
        self.label_spec()  # valide horizon >= 1, délai >= 1, prix d'exécution

    # -- passerelles ---------------------------------------------------------------------------------
    def label_spec(self) -> LabelSpec:
        return LabelSpec(self.horizon, self.delay_bars, self.exec_price)

    @property
    def purge(self) -> int:
        """Barres après la décision i au bout desquelles le label de i est connu (= délai + horizon)."""
        return self.delay_bars + self.horizon

    def as_dict(self) -> dict:
        d = asdict(self)
        d["quantiles"] = list(self.quantiles)
        return d

    def canonical(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    def hash(self) -> str:
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()[:16]

    @property
    def family(self) -> str:
        """Identifiant lisible : un champion par (marché, instrument, horizon, exécution)."""
        return f"{self.market}:{self.instrument or '*'}:h{self.horizon}d{self.delay_bars}{self.exec_price[0]}"

    def describe(self) -> list[tuple[str, str]]:
        """Description lisible pour les rapports (ce que le contrat engage)."""
        return [
            ("Instant de décision", "clôture de la barre i (barres terminées uniquement)"),
            ("Variables connues", f"informations disponibles à la clôture de i (retard supplémentaire : {self.feature_lag_bars} barre(s))"),
            ("Entrée simulée", f"{self.exec_price} de la barre i+{self.delay_bars} (au plus tôt la barre suivante)"),
            ("Sortie simulée", f"{self.exec_price} de la barre i+{self.delay_bars + self.horizon}"),
            ("Label connu à partir de", f"la barre i+{self.purge}"),
            ("Cible", f"{self.target} (quantiles {list(self.quantiles)})"),
            ("Coûts", self.cost_rule),
            ("Jours non cotés", self.non_trading_days),
            ("Observations manquantes", self.missing_observations),
        ]


# ---------------------------------------------------------------------------
# Intervalles de labels
# ---------------------------------------------------------------------------
def label_intervals(n: int, contract: PredictionContract) -> tuple[np.ndarray, np.ndarray]:
    """(début, fin) de l'intervalle de chaque label, en positions de barres : [i + délai, i + délai + horizon]."""
    i = np.arange(n)
    return i + contract.delay_bars, i + contract.purge


def known_at(contract: PredictionContract, rows: np.ndarray) -> np.ndarray:
    """Position de la barre à partir de laquelle le label de chaque ligne est connu."""
    return np.asarray(rows) + contract.purge


def purge_mask(train_rows: np.ndarray, first_eval_pos: int, contract: PredictionContract, embargo: int = 0) -> np.ndarray:
    """Lignes d'entraînement UTILISABLES pour un modèle déployé à partir de la décision `first_eval_pos`.

    Une ligne n'est utilisable que si son label est connu AVANT la première décision évaluée, avec un embargo éventuel :
    fin de l'intervalle de label <= first_eval_pos − embargo. Les lignes dont l'intervalle chevauche la période évaluée
    sont purgées.
    """
    rows = np.asarray(train_rows)
    return known_at(contract, rows) <= int(first_eval_pos) - int(embargo)


def overlapping_pairs(rows_a: np.ndarray, rows_b: np.ndarray, contract: PredictionContract) -> int:
    """Nombre de couples (a, b) dont les intervalles de labels se recouvrent : doit valoir 0 entre entraînement et évaluation."""
    a, b = np.asarray(rows_a), np.asarray(rows_b)
    if len(a) == 0 or len(b) == 0:
        return 0
    s_a, e_a = a + contract.delay_bars, a + contract.purge
    # b est trié : on compte, pour chaque a, les b dont [s_b, e_b] coupe [s_a, e_a] ; e_b = s_b + horizon
    bs = np.sort(b)
    s_b, e_b = bs + contract.delay_bars, bs + contract.purge
    # recouvrement ⇔ s_b <= e_a  et  e_b >= s_a ; avec s_b, e_b croissants : nombre = #(s_b <= e_a) − #(e_b < s_a)
    hi = np.searchsorted(s_b, e_a, side="right")
    lo = np.searchsorted(e_b, s_a, side="left")
    return int(np.maximum(hi - lo, 0).sum())
