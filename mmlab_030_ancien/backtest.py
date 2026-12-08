"""Moteur de backtest commun à tous les marchés.

Convention d'exécution (la règle essentielle de la Phase 5) :
  * la décision est prise à la CLÔTURE de la barre t, avec les seules informations connues à cet instant ;
  * l'ordre est exécuté au plus tôt à l'OUVERTURE de la barre t+1 (`delay_bars >= 1` est imposé) ;
  * la position détenue pendant la barre k est donc la décision de la barre k-1, et elle gagne le
    rendement prix[k+1] / prix[k] - 1 (prix = ouverture par défaut).
Les coûts (transaction, roulement, financement) sont propres à chaque marché et débités au
moment où ils sont engagés.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .markets import MarketSpec


@dataclass(frozen=True)
class ExecutionModel:
    price: str = "open"  # prix d'exécution : "open" (au plus tôt) ou "close" (barre suivante, plus prudent)
    delay_bars: int = 1

    def __post_init__(self):
        if self.delay_bars < 1:
            raise ValueError(
                "delay_bars doit être >= 1 : une décision prise à la clôture de la barre t "
                "ne peut pas être exécutée à ce même cours de clôture."
            )
        if self.price not in ("open", "close"):
            raise ValueError("price doit valoir 'open' ou 'close'")


def forward_return(bars: pd.DataFrame, exe: ExecutionModel, horizon: int = 1) -> pd.Series:
    """Rendement réellement capturable après une décision en t : prix[t+d+h] / prix[t+d] - 1."""
    p = bars[exe.price]
    return p.shift(-(exe.delay_bars + horizon)) / p.shift(-exe.delay_bars) - 1.0


def apply_vol_target(
    target: pd.Series, vol_bar: pd.Series, periods_per_year: int, target_vol: float, max_leverage: float = 1.0
) -> pd.Series:
    """Dimensionne la position pour viser une volatilité annuelle, SANS levier (plafond max_leverage)."""
    size = (target_vol / (vol_bar * np.sqrt(periods_per_year))).clip(upper=max_leverage)
    return (target * size).fillna(0.0)


@dataclass
class BacktestResult:
    net: pd.Series
    gross: pd.Series
    trade_cost: pd.Series
    holding_cost: pd.Series
    held: pd.Series
    turnover: pd.Series
    trades: pd.DataFrame
    periods_per_year: int


def extract_trades(held, gross, trade_cost, turnover, holding_cost) -> pd.DataFrame:
    """Transactions = séquences de positions de même signe. Le coût de sortie est rattaché à la
    transaction qui se termine, le coût d'entrée et le financement à celle qui se déroule."""
    h = held.to_numpy(float)
    sign = np.sign(h)
    prev_sign = np.r_[0.0, sign[:-1]]
    change = sign != prev_sign
    run = np.cumsum(change)
    prev_abs = np.r_[0.0, np.abs(h[:-1])]
    exit_part = np.where(change & (prev_sign != 0), prev_abs, 0.0)
    turn, tc = turnover.to_numpy(float), trade_cost.to_numpy(float)
    share = np.divide(exit_part, turn, out=np.zeros_like(turn), where=turn > 1e-12)
    exit_cost = tc * share
    df = pd.DataFrame(
        {"run": run, "sign": sign, "gross": gross.to_numpy(float), "cost": (tc - exit_cost) + holding_cost.to_numpy(float)},
        index=held.index,
    )
    df.index.name = "ts"
    g = df.reset_index().groupby("run")
    trades = pd.DataFrame(
        {"start": g["ts"].first(), "end": g["ts"].last(), "direction": g["sign"].first(),
         "bars": g.size(), "gross": g["gross"].sum(), "cost": g["cost"].sum()}
    )
    closed = pd.Series(exit_cost).groupby(run - 1).sum()
    trades["cost"] = trades["cost"] + closed.reindex(trades.index).fillna(0.0)
    trades = trades[trades["direction"] != 0].copy()
    trades["net"] = trades["gross"] - trades["cost"]
    return trades.reset_index(drop=True)


def run_backtest(
    bars: pd.DataFrame,
    target: pd.Series,
    market: MarketSpec,
    execution: ExecutionModel | None = None,
    cost_multiplier: float = 1.0,
    max_leverage: float = 1.0,
) -> BacktestResult:
    """Simule la stratégie. `target[t]` = position cible décidée à la clôture de t (en fraction du capital)."""
    execution = execution or ExecutionModel()
    tgt = target.reindex(bars.index).fillna(0.0).clip(-max_leverage, max_leverage)
    if not market.allow_short:
        tgt = tgt.clip(lower=0.0)
    held = tgt.shift(execution.delay_bars).fillna(0.0)
    price = bars[execution.price]
    period_ret = price.shift(-1) / price - 1.0

    turnover = held.diff().abs().fillna(held.abs())
    trade_cost = turnover * market.trade_cost_rate(bars)
    prev = held.shift(1).fillna(0.0)
    carried = np.where(np.sign(prev) == np.sign(held), np.minimum(prev.abs(), held.abs()), 0.0)
    trade_cost = (trade_cost + pd.Series(carried, index=held.index) * market.roll_cost_rate(bars)) * cost_multiplier
    holding = market.holding_cost_rate(bars, held)
    holding = holding.where(holding <= 0, holding * cost_multiplier)  # le stress amplifie les coûts, pas les revenus

    gross = held * period_ret
    net = gross - trade_cost - holding
    ok = period_ret.notna()  # la dernière barre n'a pas de prix suivant
    parts = [s[ok] for s in (net, gross, trade_cost, holding, held, turnover)]
    trades = extract_trades(parts[4], parts[1], parts[2], parts[5], parts[3])
    return BacktestResult(parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], trades, market.periods_per_year)


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------
def sharpe_ratio(returns, periods_per_year: int) -> float:
    """Sharpe annualisé, rendement sans risque pris nul (convention : performance en excès de liquidités)."""
    r = pd.Series(returns, dtype=float).dropna()
    sd = r.std(ddof=1) if len(r) > 2 else 0.0
    return float(r.mean() / sd * np.sqrt(periods_per_year)) if sd > 1e-12 else 0.0


def max_drawdown(returns) -> float:
    eq = (1.0 + pd.Series(returns, dtype=float).fillna(0.0)).cumprod()
    return float((eq / eq.cummax() - 1.0).min()) if len(eq) else 0.0


def _window(s: pd.Series, start=None, end=None) -> pd.Series:
    m = np.ones(len(s), dtype=bool)
    if start is not None:
        m &= s.index >= start
    if end is not None:
        m &= s.index < end
    return s[m]


def summarize(res: BacktestResult, start=None, end=None) -> dict:
    """Indicateurs d'une stratégie sur [start, end[ : performance nette, risque, rotation, espérance par transaction."""
    ppy = res.periods_per_year
    net, gross = _window(res.net, start, end), _window(res.gross, start, end)
    tc, hc = _window(res.trade_cost, start, end), _window(res.holding_cost, start, end)
    held, turn = _window(res.held, start, end), _window(res.turnover, start, end)
    n = len(net)
    tr = res.trades
    if start is not None:
        tr = tr[tr["start"] >= start]
    if end is not None:
        tr = tr[tr["start"] < end]
    wins, losses = tr[tr["gross"] > 0]["gross"], tr[tr["gross"] <= 0]["gross"]
    growth = float((1.0 + net).prod()) if n else 1.0
    return {
        "n_obs": n,
        "sharpe": sharpe_ratio(net, ppy),
        "ann_return": growth ** (ppy / n) - 1.0 if n and growth > 0 else float("nan"),
        "ann_vol": float(net.std(ddof=1) * np.sqrt(ppy)) if n > 2 else 0.0,
        "max_dd": max_drawdown(net),
        "turnover_ann": float(turn.mean() * ppy) if n else 0.0,
        "exposure": float((held.abs() > 1e-9).mean()) if n else 0.0,
        "cost_drag_ann": float((tc + hc).mean() * ppy) if n else 0.0,
        "gross_sharpe": sharpe_ratio(gross, ppy),
        "n_trades": int(len(tr)),
        "win_rate_gross": float((tr["gross"] > 0).mean()) if len(tr) else float("nan"),
        "avg_gain": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(-losses.mean()) if len(losses) else 0.0,
        "avg_cost": float(tr["cost"].mean()) if len(tr) else 0.0,
        "expectancy_net": float(tr["net"].mean()) if len(tr) else 0.0,  # = p*G - (1-p)*L - C
    }


def block_stability(net: pd.Series, periods_per_year: int, n_blocks: int = 4) -> dict:
    """Le résultat dépend-il d'un seul épisode ? Sharpe par sous-période et part du gain total du meilleur bloc."""
    chunks = np.array_split(net.to_numpy(float), n_blocks)
    sharpes = [sharpe_ratio(c, periods_per_year) for c in chunks]
    pnl = np.array([c.sum() for c in chunks])
    total = pnl.sum()
    return {
        "block_sharpes": sharpes,
        "n_positive": int(sum(s > 0 for s in sharpes)),
        "max_share": float(pnl.max() / total) if total > 0 else 1.0,
    }


def performance_by_regime(net: pd.Series, regimes: pd.Series, periods_per_year: int) -> pd.DataFrame:
    """Performance par régime de marché (régimes estimés sans information du futur)."""
    reg = regimes.reindex(net.index)
    rows = []
    for k in sorted(reg.dropna().unique()):
        r = net[reg == k]
        rows.append({
            "régime": int(k), "barres": len(r), "part": len(r) / len(net),
            "rendement_ann": float(r.mean() * periods_per_year),
            "vol_ann": float(r.std(ddof=1) * np.sqrt(periods_per_year)) if len(r) > 2 else 0.0,
            "sharpe": sharpe_ratio(r, periods_per_year),
        })
    return pd.DataFrame(rows)


def prediction_metrics(expected: pd.Series, realized: pd.Series) -> dict:
    """Qualité des PRÉVISIONS (distincte de la qualité de la stratégie) : direction, erreurs, R² hors échantillon."""
    df = pd.concat([expected.rename("e"), realized.rename("y")], axis=1).dropna()
    if len(df) < 30:
        return {}
    nz = df[df["e"] != 0]
    mse, mse0 = float(((df["y"] - df["e"]) ** 2).mean()), float((df["y"] ** 2).mean())
    return {
        "directional_accuracy": float((np.sign(nz["e"]) == np.sign(nz["y"])).mean()) if len(nz) else float("nan"),
        "mae": float((df["y"] - df["e"]).abs().mean()),
        "rmse": mse**0.5,
        "r2_oos_vs_zero": 1.0 - mse / mse0,  # > 0 : meilleur que prédire un rendement nul
        "corr": float(df["e"].corr(df["y"])),
    }


def probability_metrics(p_up, up, base_rate: float, n_bins: int = 5, benchmark=None) -> dict:
    """Qualité de prévisions de probabilité de hausse (distincte de la qualité de la stratégie).

    * Brier et log-loss, comparés à une prévision de référence : une constante (`base_rate`, connue à l'entraînement)
      ou, si `benchmark` est fourni, une probabilité de référence par observation (ex. fréquence glissante connue) ;
      le score de Brier relatif (BSS) est > 0 si et seulement si les probabilités font mieux que cette référence ;
    * AUC (pouvoir de classement, indépendant de la calibration) ;
    * calibration : fréquence observée de hausse par tranche de probabilité prévue (ECE = écart moyen pondéré).
    """
    from scipy.stats import rankdata

    cols = [pd.Series(p_up, dtype=float).rename("p"), pd.Series(up, dtype=float).rename("y")]
    if benchmark is not None:
        cols.append(pd.Series(benchmark, dtype=float).rename("b"))
    df = pd.concat(cols, axis=1).dropna()
    n = len(df)
    if n < 30:
        return {"n": n}
    p, y = df["p"].to_numpy(), df["y"].to_numpy()
    b = float(np.clip(base_rate, 1e-6, 1 - 1e-6))
    bv = np.clip(df["b"].to_numpy(), 1e-6, 1 - 1e-6) if benchmark is not None else np.full(n, b)
    brier, brier0 = float(np.mean((p - y) ** 2)), float(np.mean((bv - y) ** 2))
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    ll = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    ll0 = float(-np.mean(y * np.log(bv) + (1 - y) * np.log(1 - bv)))
    n1 = float(y.sum())
    n0 = n - n1
    auc = float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 > 0 and n0 > 0 else float("nan")
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, max(len(edges) - 2, 0))
    table, ece = [], 0.0
    for k in range(max(len(edges) - 1, 1)):
        m = which == k
        if m.any():
            table.append({"bin": k, "n": int(m.sum()), "p_mean": float(p[m].mean()), "freq_up": float(y[m].mean())})
            ece += m.mean() * abs(float(p[m].mean()) - float(y[m].mean()))
    return {
        "n": n, "brier": brier, "brier_base": brier0, "bss": 1.0 - brier / brier0 if brier0 > 0 else float("nan"),
        "logloss": ll, "logloss_base": ll0, "auc": auc,
        "directional_accuracy": float(((p > 0.5) == (y == 1)).mean()),
        "p_mean": float(p.mean()), "freq_up": float(y.mean()), "base_rate": b,
        "benchmark": "frequence_glissante" if benchmark is not None else "frequence_entrainement",
        "ece": float(ece), "calibration": table,
    }
