"""Variables explicatives, cibles, clé de modèle et sonde de causalité.

RÈGLE ABSOLUE : la variable de la ligne t n'utilise que des données connues à la clôture de la barre t. Chaque variable est calculée
par fenêtres glissantes ou moyennes exponentielles « vers l'arrière » ; la sonde de causalité (`causality_probe`) le vérifie
mécaniquement : elle recalcule les variables sur un historique tronqué en t et exige exactement la même valeur qu'avec l'historique
complet.

Les variables sont NORMALISÉES par la volatilité propre de chaque actif : un mouvement de « 1,5 écart-type » a le même sens pour
Bitcoin et pour une petite crypto. C'est ce qui permet à UN modèle d'apprendre sur des centaines de marchés à la fois.
Aucune variable n'identifie l'actif (pas de symbole, pas de prix en niveau) : le modèle apprend des régularités, pas des noms.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .labeling import LabelSpec
from .markets import MarketSpec

WARMUP = 100  # barres nécessaires avant que toutes les fenêtres soient remplies (bougies quotidiennes)
WARMUP_INTRADAY = 240  # idem pour les bougies intrajournalières (variables à plus long terme)

BASE_FEATURES: list[str] = [
    # rendements passés, en unités de volatilité
    "r1", "r2", "r3", "r5", "r10", "r20", "r40", "r60", "r5_prev", "r20_prev",
    # volatilité et amplitude
    "vol_ratio_5_30", "vol_ratio_30_90", "vol_level", "range1", "range_ratio", "range_ref",
    # forme de la bougie
    "clv", "body", "gap",
    # tendance et position dans l'intervalle récent
    "ma10", "ma20", "ma50", "ma100", "ma_slope20", "rsi14", "bb_pos20", "don_pos20", "dd90", "up90", "days_since_high60",
    # volume (absent pour certains marchés : valeurs manquantes gérées par le modèle)
    "vol_z20", "vol_trend", "dvol_level", "amihud20",
    # forme de la distribution récente, dépendance, calendrier
    "skew30", "maxret30", "minret30", "ac40", "streak", "dow_sin", "dow_cos",
]
# Bougies intrajournalières (4 h) : l'heure de la journée (saisonnalité intrajournalière) et des variables à plus long terme (20, 40 jours)
INTRADAY_EXTRA: list[str] = ["hod_sin", "hod_cos", "r120", "r240", "ma200"]
FEATURES: list[str] = BASE_FEATURES  # jeu quotidien, conservé tel quel
VOLUME_FEATURES = ["vol_z20", "vol_trend", "dvol_level", "amihud20"]
CORE_FEATURES = [f for f in FEATURES if f not in VOLUME_FEATURES]


def is_intraday(bar_hours: float) -> bool:
    return float(bar_hours) < 20.0


def feature_names(bar_hours: float = 24.0) -> list[str]:
    """Variables du modèle selon la durée de la barre : le jeu quotidien, complété pour les bougies intrajournalières."""
    return list(BASE_FEATURES) + (list(INTRADAY_EXTRA) if is_intraday(bar_hours) else [])


def warmup_bars(bar_hours: float = 24.0) -> int:
    return WARMUP_INTRADAY if is_intraday(bar_hours) else WARMUP


def _ewm_std(x: pd.Series, span: int, min_periods: int) -> pd.Series:
    return x.ewm(span=span, min_periods=min_periods, adjust=False).std(bias=False)


def _ewm_mean(x: pd.Series, span: int, min_periods: int) -> pd.Series:
    return x.ewm(span=span, min_periods=min_periods, adjust=False).mean()


def _streak(r1: np.ndarray) -> np.ndarray:
    """Longueur signée de la série de hausses (+) ou de baisses (−) consécutives, bornée à ±7 puis ramenée à [-1, 1]."""
    s = np.sign(r1)
    out = np.zeros(len(r1))
    run = 0.0
    for i in range(len(r1)):
        si = s[i]
        if not np.isfinite(si) or si == 0:
            run = 0.0
        elif run * si > 0:
            run += si
        else:
            run = si
        out[i] = np.clip(run, -7.0, 7.0) / 7.0
    return out


def compute_features(bars: pd.DataFrame, market: MarketSpec) -> tuple[pd.DataFrame, pd.Series]:
    """Variables explicatives (colonnes `FEATURES`) et volatilité de référence `sig` (écart-type exponentiel des rendements, portée 30)."""
    o, h, l, c = (bars[k].astype(float) for k in ("open", "high", "low", "close"))
    v = bars["volume"].astype(float) if "volume" in bars else pd.Series(np.nan, index=bars.index)
    lc = np.log(c)
    r1 = lc.diff()
    sig = _ewm_std(r1, 30, 20).clip(lower=1e-6)
    f: dict[str, pd.Series] = {}
    f["r1"] = r1 / sig
    for k in (2, 3, 5, 10, 20, 40, 60):
        f[f"r{k}"] = (lc - lc.shift(k)) / (sig * np.sqrt(k))
    f["r5_prev"] = (lc.shift(5) - lc.shift(10)) / (sig * np.sqrt(5))
    f["r20_prev"] = (lc.shift(20) - lc.shift(40)) / (sig * np.sqrt(20))
    s5 = _ewm_std(r1, 5, 4).clip(lower=1e-6)
    s90 = _ewm_std(r1, 90, 60).clip(lower=1e-6)
    f["vol_ratio_5_30"] = np.log(s5 / sig)
    f["vol_ratio_30_90"] = np.log(sig / s90)
    f["vol_level"] = np.log(sig * np.sqrt(market.periods_per_year))
    rng = np.log(h / l).clip(lower=0.0)
    rng5, rng20 = _ewm_mean(rng, 5, 4), _ewm_mean(rng, 20, 10)
    f["range1"] = (rng / (1.6 * sig)).clip(0.0, 6.0)
    f["range_ratio"] = np.log((rng5 + 1e-5) / (rng20 + 1e-5))
    f["range_ref"] = np.log((rng20 + 1e-5) / sig)
    span = (h - l).where(h > l)
    f["clv"] = ((2.0 * c - h - l) / span).fillna(0.0).clip(-1.0, 1.0)
    f["body"] = np.log(c / o) / sig
    f["gap"] = np.log(o / c.shift(1)) / sig
    smas = {}
    for k in (10, 20, 50, 100):
        smas[k] = c.rolling(k, min_periods=k).mean()
        f[f"ma{k}"] = np.log(c / smas[k]) / (sig * np.sqrt(k))
    f["ma_slope20"] = np.log(smas[20] / smas[20].shift(5)) / (sig * np.sqrt(5))
    d = c.diff()
    au = _ewm_mean(d.clip(lower=0.0), 27, 14)  # Wilder : alpha = 1/14  <=>  span = 27
    ad = _ewm_mean((-d).clip(lower=0.0), 27, 14)
    rsi = 100.0 - 100.0 / (1.0 + au / (ad + 1e-12))
    f["rsi14"] = (rsi - 50.0) / 50.0
    sd20 = c.rolling(20, min_periods=20).std(ddof=0)
    f["bb_pos20"] = ((c - smas[20]) / (2.0 * sd20.where(sd20 > 0))).clip(-3.0, 3.0)
    hi20, lo20 = h.rolling(20, min_periods=20).max(), l.rolling(20, min_periods=20).min()
    dp = (c - lo20) / (hi20 - lo20).where(hi20 > lo20)
    f["don_pos20"] = dp.fillna(0.5).where(hi20.notna())
    hi90, lo90 = c.rolling(90, min_periods=60).max(), c.rolling(90, min_periods=60).min()
    f["dd90"] = np.log(c / hi90) / (sig * np.sqrt(20))
    f["up90"] = np.log(c / lo90) / (sig * np.sqrt(20))
    f["days_since_high60"] = c.rolling(60, min_periods=60).apply(lambda x: 59.0 - np.argmax(x), raw=True) / 59.0
    # volume : seulement s'il existe vraiment (le forex fourni par certaines sources n'en a pas)
    usable = bool(v.notna().any() and (v > 0).mean() > 0.5)
    if usable:
        lv = np.log1p(v.clip(lower=0.0))
        sdv = lv.rolling(20, min_periods=20).std(ddof=0)
        f["vol_z20"] = ((lv - lv.rolling(20, min_periods=20).mean()) / sdv.where(sdv > 0)).clip(-4.0, 4.0)
        f["vol_trend"] = np.log((_ewm_mean(v, 5, 4) + 1.0) / (_ewm_mean(v, 30, 20) + 1.0))
        dv = c * v
        f["dvol_level"] = np.log1p(dv.rolling(30, min_periods=20).mean())
        f["amihud20"] = np.log((r1.abs() / (dv + 1.0)).rolling(20, min_periods=15).mean() + 1e-15)
    else:
        for k in VOLUME_FEATURES:
            f[k] = pd.Series(np.nan, index=bars.index)
    f["skew30"] = r1.rolling(30, min_periods=20).skew()
    f["maxret30"] = r1.rolling(30, min_periods=20).max() / sig
    f["minret30"] = r1.rolling(30, min_periods=20).min() / sig
    f["ac40"] = r1.rolling(40, min_periods=30).corr(r1.shift(1))
    f["streak"] = pd.Series(_streak(r1.to_numpy(float)), index=bars.index)
    period = 7.0 if market.calendar == "all_days" else 5.0
    dow = pd.Series(bars.index.dayofweek.to_numpy(float), index=bars.index)
    f["dow_sin"] = np.sin(2.0 * np.pi * dow / period)
    f["dow_cos"] = np.cos(2.0 * np.pi * dow / period)
    bar_hours = float(getattr(market, "bar_hours", 24.0))
    if is_intraday(bar_hours):
        hod = pd.Series(bars.index.hour.to_numpy(float) + bars.index.minute.to_numpy(float) / 60.0, index=bars.index)
        f["hod_sin"] = np.sin(2.0 * np.pi * hod / 24.0)
        f["hod_cos"] = np.cos(2.0 * np.pi * hod / 24.0)
        f["r120"] = (lc - lc.shift(120)) / (sig * np.sqrt(120))
        f["r240"] = (lc - lc.shift(240)) / (sig * np.sqrt(240))
        sma200 = c.rolling(200, min_periods=200).mean()
        f["ma200"] = np.log(c / sma200) / (sig * np.sqrt(200))
    X = pd.DataFrame(f, index=bars.index)[feature_names(bar_hours)].replace([np.inf, -np.inf], np.nan)
    return X, sig


def valid_rows(X: pd.DataFrame, sig: pd.Series) -> np.ndarray:
    """Lignes exploitables : historique suffisant, volatilité positive, toutes les variables « cœur » finies (le volume peut manquer)."""
    names = list(X.columns)
    core = [c for c in names if c not in VOLUME_FEATURES]
    ok = np.isfinite(X[core].to_numpy(float)).all(axis=1) & np.isfinite(sig.to_numpy(float)) & (sig.to_numpy(float) > 0)
    warm = WARMUP_INTRADAY if "r240" in names else WARMUP
    ok &= np.arange(len(X)) >= warm - 1
    return ok


def compute_targets(bars: pd.DataFrame, label: LabelSpec, sig: pd.Series) -> pd.DataFrame:
    """Cibles (INCONNUES au moment de la décision, jamais utilisées comme variables) :
    `fwd_ret` rendement logarithmique ouverture→ouverture après le délai d'exécution ; `up` hausse (1) ou baisse (0) ;
    `y_vol` log de l'amplitude (haut/bas) des barres tenues, rapportée à la volatilité connue en t (cible de la tête « volatilité »).
    """
    d, hz = label.delay_bars, label.horizon
    o = bars["open"].astype(float)
    entry, exit_ = o.shift(-d), o.shift(-(d + hz))
    fwd = np.log(exit_ / entry)
    up = (fwd > 0).astype(float).where(fwd.notna())
    rng = np.log(bars["high"].astype(float) / bars["low"].astype(float)).clip(lower=0.0)
    fr = rng.shift(-(d + hz - 1)).rolling(hz, min_periods=hz).mean()  # amplitude moyenne des barres tenues (t+d … t+d+h−1)
    y_vol = np.log(fr + 1e-4) - np.log(sig)
    return pd.DataFrame({"fwd_ret": fwd, "up": up, "y_vol": y_vol.where(fr.notna())}, index=bars.index)


def schema_hash(columns: list[str], label: LabelSpec) -> str:
    payload = json.dumps({"columns": list(columns), "label": label.as_dict()}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def model_key(market: str, symbol: str, label: LabelSpec) -> str:
    """Clé de la famille de modèles : UNE par classe d'actifs et par contrat (le symbole n'y figure pas : le modèle est commun)."""
    return f"{market}_POOL_h{label.horizon}d{label.delay_bars}{label.exec_price[0]}"


def causality_probe(bars: pd.DataFrame, market: MarketSpec, n_cuts: int = 6, seed: int = 0, tol: float = 1e-9) -> dict:
    """Vérifie mécaniquement qu'aucune variable ne voit le futur : variables recalculées sur l'historique tronqué en t = variables du jeu complet."""
    X, sig = compute_features(bars, market)
    names = list(X.columns)
    n = len(bars)
    warm = warmup_bars(getattr(market, "bar_hours", 24.0))
    if n < warm + 20:
        return {"ok": True, "n_cuts": 0, "max_abs_diff": 0.0, "bad_features": [], "note": "historique trop court pour la sonde"}
    rng = np.random.default_rng(seed)
    cuts = sorted(set(int(x) for x in rng.integers(warm, n - 1, size=n_cuts)) | {n - 2})
    worst, bad = 0.0, set()
    for cut in cuts:
        Xc, sc = compute_features(bars.iloc[: cut + 1], market)
        a, b = Xc.iloc[-1].to_numpy(float), X.iloc[cut].to_numpy(float)
        both = np.isfinite(a) & np.isfinite(b)
        diff = np.abs(a - b)
        miss = np.isfinite(a) != np.isfinite(b)  # NaN d'un côté seulement : la variable dépend de lignes postérieures
        for j in np.flatnonzero(miss | (both & (diff > tol * (1.0 + np.abs(b))))):
            bad.add(names[j])
        if both.any():
            worst = max(worst, float(diff[both].max()))
        if abs(float(sc.iloc[-1]) - float(sig.iloc[cut])) > tol * (1.0 + abs(float(sig.iloc[cut]))):
            bad.add("sig")
    return {"ok": not bad, "n_cuts": len(cuts), "max_abs_diff": worst, "bad_features": sorted(bad)}
