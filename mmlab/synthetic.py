"""Marchés SYNTHÉTIQUES pour tester la mécanique du modèle commun (jamais pour juger un marché réel).

Chaque actif suit une volatilité de type GARCH(1,1) (l'agitation est persistante, donc prévisible), un facteur de marché commun
(les actifs bougent ensemble, comme les cryptos un jour de krach) et, si on le demande, un VRAI avantage de direction planté :
retour à la moyenne du rendement de la veille (`reversal`) et suivi de tendance sur 5 jours (`momentum`).

  * `reversal = momentum = 0`  → monde SANS signal : le modèle doit apprendre la volatilité, trouver une direction proche du hasard
    et ne jamais déclarer d'avantage (contrôle négatif) ;
  * `reversal`, `momentum` > 0 → monde AVEC signal : le modèle doit le retrouver (contrôle positif).

Les fichiers écrits sont au format « klines » Binance (sans en-tête, 12 colonnes, millisecondes), exactement celui que l'interface
télécharge : le trajet complet importation → audit → entraînement → prédiction est ainsi exercé tel quel.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

DAY_MS = 86_400_000


def make_asset(seed: int, n: int, start: str = "2018-01-01", reversal: float = 0.0, momentum: float = 0.0, market_returns: np.ndarray | None = None,
               beta: float = 1.0, base_vol: float = 0.04, bar_hours: float = 24.0) -> pd.DataFrame:
    """`n` barres de `bar_hours` heures ; les volatilités sont celles d'une journée, ramenées à la durée de la barre (racine du temps)."""
    rng = np.random.default_rng(seed)
    dt = bar_hours / 24.0
    omega, alpha, bet = 0.06, 0.10, 0.84  # GARCH(1,1) : persistance 0,94, variance moyenne normalisée à 1
    h = np.empty(n)
    r = np.empty(n)
    sd_arr = np.empty(n)
    idio_vol = base_vol * rng.uniform(0.7, 1.5) * np.sqrt(dt)
    z_prev = np.zeros(6)
    shock2 = 1.0
    h[0] = 1.0
    for t in range(n):
        if t > 0:
            h[t] = omega + alpha * shock2 + bet * h[t - 1]
        sd = idio_vol * np.sqrt(h[t])
        eps = rng.standard_t(5) / np.sqrt(5.0 / 3.0)
        drift = sd * (-reversal * z_prev[0] + momentum * z_prev[:5].sum() / np.sqrt(5.0))
        mk = beta * (market_returns[t] if market_returns is not None else 0.0)
        r[t] = drift + sd * eps + mk
        sd_arr[t] = sd
        shock2 = eps * eps
        z_prev = np.roll(z_prev, 1)
        z_prev[0] = (r[t] - mk) / max(sd, 1e-9)
    close = 100.0 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[100.0], close[:-1]]) * np.exp(rng.normal(0, 0.0005, n))
    # trajectoire intrajournalière (24 pas) ramenée au mouvement ouverture → clôture : le haut/bas reflète vraiment la volatilité du jour
    steps = 24 if bar_hours >= 24 else max(4, int(2 * bar_hours))  # pas intrabarre
    sd_eff = np.sqrt(sd_arr**2 + (beta * 0.025 * np.sqrt(dt)) ** 2)
    w = rng.standard_normal((n, steps)) * (sd_eff / np.sqrt(float(steps)))[:, None]
    net = np.log(close / open_)
    path = np.cumsum(w - w.mean(axis=1, keepdims=True) + net[:, None] / float(steps), axis=1)
    high = open_ * np.exp(np.maximum(path.max(axis=1), 0.0))
    low = open_ * np.exp(np.minimum(path.min(axis=1), 0.0))
    vol = np.exp(8.0 + 0.8 * np.log(h) + rng.normal(0, 0.35, n) + 4.0 * np.abs(r))
    idx = pd.date_range(start, periods=n, freq=pd.Timedelta(hours=bar_hours), tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def write_klines(df: pd.DataFrame, path, bar_hours: float = 24.0) -> pathlib.Path:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = (df.index.view("int64") if hasattr(df.index, "view") else df.index.asi8)
    t = np.asarray(df.index.tz_convert("UTC").tz_localize(None).values.astype("datetime64[ms]").astype("int64"))
    lines = []
    for i, (ts, row) in enumerate(zip(t, df.itertuples(index=False))):
        lines.append(f"{ts},{row.open:.8f},{row.high:.8f},{row.low:.8f},{row.close:.8f},{row.volume:.4f},{ts + int(bar_hours * 3_600_000) - 1},{row.volume * row.close:.4f},100,0,0,0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def make_universe(out_dir, n_assets: int = 24, signal: float = 0.0, seed: int = 7, min_bars: int = 400, max_bars: int = 1500, end: str = "2024-12-31",
                  bar_hours: float = 24.0) -> list[tuple[str, pathlib.Path]]:
    """Écrit `n_assets` fichiers klines dans `out_dir` ; retourne [(symbole, chemin)]. `signal` règle l'avantage planté (0 = aucun).
    `min_bars` / `max_bars` sont des nombres de BARRES (de `bar_hours` heures)."""
    rng = np.random.default_rng(seed)
    end_ts = pd.Timestamp(end, tz="UTC")
    step = pd.Timedelta(hours=bar_hours)
    n_mk = max_bars + 5
    mkt = 0.025 * np.sqrt(bar_hours / 24.0) * rng.standard_t(5, n_mk) / np.sqrt(5.0 / 3.0)  # facteur de marché commun (aligné sur la fin)
    out = []
    for i in range(n_assets):
        n = int(rng.integers(min_bars, max_bars))
        start = end_ts - step * (n - 1)
        df = make_asset(seed * 1000 + i, n, start.strftime("%Y-%m-%d %H:%M"), reversal=signal, momentum=signal * 0.6, market_returns=mkt[-n:], beta=float(rng.uniform(0.6, 1.3)), bar_hours=bar_hours)
        sym = f"SYN{i:03d}USDT"
        out.append((sym, write_klines(df, pathlib.Path(out_dir) / f"{sym}_{int(bar_hours)}{'h' if bar_hours < 24 else 'd'}.csv", bar_hours)))
    return out
