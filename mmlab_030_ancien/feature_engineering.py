"""Variables explicatives, étiquettes et schéma : UNE seule définition pour les trois environnements.

L'entraînement, la validation et la prédiction appellent exactement les mêmes fonctions. C'est la protection
contre le « décalage entraînement/service » (training-serving skew) : un modèle appris avec une définition des
variables ne doit jamais être utilisé avec une autre. Le schéma (liste ordonnée des colonnes + définition de
l'étiquette) est haché et conservé avec le modèle ; la prédiction refuse un schéma différent.

Conventions (identiques à `backtest.py`) : la décision est prise à la CLÔTURE de la barre t, l'ordre est exécuté
`delay_bars` barres plus tard (au moins 1), et l'étiquette est le rendement capturable
prix[t + délai + horizon] / prix[t + délai] - 1. Elle n'est connue qu'à la barre t + délai + horizon : c'est la « purge ».
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .backtest import ExecutionModel, forward_return
from .features import build_features
from .markets import MarketSpec

# Variables calculées mais jamais fournies au modèle : elles servent à dimensionner les positions et à
# exprimer les étiquettes en unités de volatilité.
NON_FEATURE_COLUMNS = ("vol_ewma",)


@dataclass(frozen=True)
class LabelSpec:
    """Définition de ce que le modèle prédit : l'actif est fixé ailleurs, ici l'horizon et l'exécution."""

    horizon: int = 1  # nombre de barres sur lequel le rendement est mesuré
    delay_bars: int = 1  # délai entre la décision (clôture de t) et l'exécution ; >= 1 imposé
    exec_price: str = "open"

    def __post_init__(self):
        if self.horizon < 1:
            raise ValueError("horizon doit être >= 1")
        self.execution()  # valide delay_bars >= 1 et le prix d'exécution

    def execution(self) -> ExecutionModel:
        return ExecutionModel(self.exec_price, self.delay_bars)

    @property
    def purge(self) -> int:
        """Nombre de barres avant lesquelles l'étiquette d'une ligne n'est pas encore connue."""
        return self.delay_bars + self.horizon

    def as_dict(self) -> dict:
        return asdict(self)


def make_features(bars: pd.DataFrame, market: MarketSpec) -> pd.DataFrame:
    """Toutes les variables causales (y compris `vol_ewma`, non apprise). Voir `features.build_features`."""
    return build_features(bars, market)


def feature_columns(feats: pd.DataFrame) -> list[str]:
    """Colonnes fournies au modèle, dans l'ordre : toutes sauf celles qui ne sont pas des variables d'apprentissage."""
    return [c for c in feats.columns if c not in NON_FEATURE_COLUMNS]


def make_labels(bars: pd.DataFrame, label: LabelSpec, vol: pd.Series) -> pd.DataFrame:
    """Étiquettes par barre de décision : `ret` (rendement capturable), `up` (1 si > 0, sinon 0) et `z` (ret / volatilité).

    Les dernières `label.purge` lignes sont NaN : leur futur n'existe pas encore.
    """
    ret = forward_return(bars, label.execution(), label.horizon)
    up = (ret > 0).astype(float).where(ret.notna())
    return pd.DataFrame({"ret": ret, "up": up, "z": ret / vol}, index=bars.index)


def schema_hash(columns: list[str], label: LabelSpec) -> str:
    """Empreinte du schéma : change si une colonne, son ordre ou la définition de l'étiquette change."""
    payload = "|".join(columns) + "#" + repr(sorted(label.as_dict().items()))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def model_key(market: str, symbol: str, label: LabelSpec) -> str:
    """Identifiant d'une famille de modèles : un champion par (marché, symbole, horizon, exécution)."""
    return f"{market}:{symbol}:h{label.horizon}d{label.delay_bars}{label.exec_price[0]}"


def last_labelled_row(cutoff_pos: int, label: LabelSpec) -> int:
    """Dernière ligne dont l'étiquette est connue quand on dispose des données jusqu'à la position `cutoff_pos`."""
    return int(cutoff_pos - label.purge)


def feature_matrix(bars: pd.DataFrame, market: MarketSpec, columns: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """(variables dans l'ordre du schéma, volatilité EWMA). Lève KeyError si une colonne attendue n'existe pas."""
    feats = make_features(bars, market)
    cols = list(columns) if columns is not None else feature_columns(feats)
    missing = [c for c in cols if c not in feats.columns]
    if missing:
        raise KeyError(f"colonnes attendues absentes des données : {missing}")
    return feats[cols], feats["vol_ewma"]


def valid_rows(X: pd.DataFrame) -> np.ndarray:
    """Lignes exploitables : aucune variable manquante (convention commune à l'entraînement et à la prédiction)."""
    return X.notna().all(axis=1).to_numpy()


def direction_labels(bars: pd.DataFrame, label: LabelSpec) -> pd.Series:
    """Direction réalisée (1 = hausse, 0 = sinon) de chaque barre de décision ; NaN tant que le futur n'existe pas."""
    ret = forward_return(bars, label.execution(), label.horizon)
    return (ret > 0).astype(float).where(ret.notna())


def trailing_base_rate(up: pd.Series, label: LabelSpec, base_rate: float, window: int = 250, min_periods: int = 60) -> pd.Series:
    """Fréquence de hausse GLISSANTE connue à l'instant de chaque décision : la référence « naïve » des probabilités.

    À la clôture de la barre t, seules les étiquettes des lignes <= t - purge sont connues (leur rendement est terminé) ;
    la décision en t n'utilise donc jamais un résultat futur. Tant que l'historique connu est trop court, on retient la
    fréquence de l'entraînement. Un modèle doit faire mieux que cette référence pour mériter d'être qualifié de prédictif.
    """
    known = up.shift(label.purge)  # l'étiquette de la ligne t - purge devient connue à la barre t
    return known.rolling(window, min_periods=min_periods).mean().fillna(base_rate)
