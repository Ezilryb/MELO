"""Simulations de Monte-Carlo du PROTOCOLE (pas d'un modèle) : à quelle fréquence promeut-il à tort, détecte-t-il un vrai avantage,
et combien de temps met le suivi à s'alarmer quand l'avantage disparaît ?

Règles (cahier des charges §9) :
  * chaque scénario est joué sur de NOMBREUX mondes indépendants (graines consécutives) ; AUCUNE graine n'est choisie : toutes
    les exécutions sont enregistrées, y compris les erreurs, et agrégées ;
  * chaque taux est donné avec son intervalle EXACT de Clopper-Pearson ; le nombre de mondes est justifié par une analyse de
    puissance (`worlds_needed_for_rate_bound`) : 300 mondes sans aucune fausse promotion bornent le taux sous 1 % à 95 % ;
  * le protocole simulé est celui de la production (mêmes critères, mêmes seuils) ; seule la version ALLÉGÉE de la politique
    (`ProtocolPolicy.fast`, moins de familles de modèles et de rééchantillonnages) est utilisée pour tenir sur un poste ordinaire.

Limites assumées : le générateur est SYNTHÉTIQUE (marché quotidien de type cryptomonnaie, un actif) ; les corrélations entre
actifs ne sont pas simulées ici ; ces taux décrivent le comportement du protocole dans ces mondes, pas sur des marchés réels.

    python -m mmlab.montecarlo --worlds null=1000,weak=150,medium=150,strong=150 --out sortie_mc [--resume]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import run_backtest, sharpe_ratio
from .bundle import score_bundle
from .calibration import log_loss_vec
from .cost_models import CostScenario, scenario_market
from .data import DataConnector, SyntheticConnector, SyntheticUniverse, SynthSpec, load_dataset
from .labeling import PredictionContract
from .markets import get_market
from .monitor import MonitorPolicy, cusum_check, net_performance_check, relationship_drift
from .protocol import ProtocolPolicy, prepare, run_protocol
from .stats import clopper_pearson, worlds_needed_for_halfwidth, worlds_needed_for_rate_bound
from .validation import TrialLedger

START, END = "2008-01-02", "2021-12-31"  # 5 113 barres quotidiennes (marché 7 jours sur 7)
FINAL_BARS = 1000  # test final : assez long pour qu'un avantage fort soit détectable (voir la puissance dans le rapport)
SHIFT = 2.5  # multiplicateur de volatilité du scénario « changement de régime »


@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    truth: str  # no_effect | effect | effect_lost (perdu AVANT le test) | effect_then_lost (perdu APRÈS la validation) : nomme le taux
    strength: float = 0.0
    halflife: int = 20
    tail_df: float = 3.5
    change: str = "none"  # none | vanish_at_final | flip_at_final | vanish_after | flip_after | vol_at_final
    data_faults: bool = False
    true_cost_mult: float = 1.0  # coûts RÉELS / coûts modélisés (non connus du protocole)
    monitor_bars: int = 0  # barres de suivi après la validation (mesure du délai de détection)
    note: str = ""


SCENARIOS: dict[str, Scenario] = {s.name: s for s in (
    Scenario("null", "Aucun signal", "no_effect", note="rendements sans aucune prévisibilité injectée"),
    Scenario("weak", "Signal faible", "effect", strength=0.10, note="tendance injectée : 10 % de la volatilité quotidienne"),
    Scenario("medium", "Signal moyen", "effect", strength=0.25),
    Scenario("strong", "Signal fort", "effect", strength=0.50),
    Scenario("transient_before_test", "Signal qui disparaît avant le test final", "effect_lost", strength=0.5, change="vanish_at_final",
             note="le développement voit l'effet ; le test final n'en voit plus"),
    Scenario("sign_flip_before_test", "Inversion de signe avant le test final", "effect_lost", strength=0.5, change="flip_at_final",
             note="ce qui prédisait la hausse prédit la baisse dès le test final"),
    Scenario("vol_regime_change", "Changement de régime de volatilité (sans signal)", "no_effect", change="vol_at_final",
             note=f"volatilité ×{SHIFT} dès le test final"),
    Scenario("fat_tails", "Queues très épaisses (sans signal)", "no_effect", tail_df=2.3, note="Student à 2,3 degrés de liberté : kurtosis quasi infinie"),
    Scenario("data_faults", "Trous, révisions et calendrier perturbé (sans signal)", "no_effect", data_faults=True,
             note="3 % de barres manquantes, un trou de 20 barres, 0,5 % de cours révisés après coup"),
    Scenario("costs_underestimated", "Signal fort mais coûts réels sous-estimés", "effect", strength=0.5, true_cost_mult=8.0,
             note="les coûts réels valent 8 fois ceux du modèle (le protocole teste ×2 et ×3) ; promotion « dangereuse » si le Sharpe réel est <= 0"),
    Scenario("stable_after_promotion", "Signal fort qui persiste après la promotion", "effect", strength=0.5, monitor_bars=500,
             note="mesure des FAUSSES ALARMES du suivi quand l'avantage persiste"),
    Scenario("vanish_after_promotion", "Signal qui disparaît après la promotion", "effect_then_lost", strength=0.5, change="vanish_after", monitor_bars=500,
             note="mesure du DÉLAI DE DÉTECTION du suivi"),
    Scenario("flip_after_promotion", "Signal qui s'inverse après la promotion", "effect_then_lost", strength=0.5, change="flip_after", monitor_bars=500,
             note="mesure du DÉLAI DE DÉTECTION du suivi"),
)}
DEFAULT_PLAN = {"null": 1000, "weak": 150, "medium": 150, "strong": 150, "transient_before_test": 150, "sign_flip_before_test": 150, "vol_regime_change": 300,
                "fat_tails": 300, "data_faults": 100, "costs_underestimated": 100, "stable_after_promotion": 100, "vanish_after_promotion": 100,
                "flip_after_promotion": 100}
SEED0 = 1000  # graines consécutives à partir de 1000 : aucune sélection


class FaultyConnector(DataConnector):
    """Dégrade les données BRUTES d'un connecteur : barres manquantes, trou de 20 barres, cours révisés après coup."""

    def __init__(self, inner: DataConnector, seed: int):
        self.inner, self.seed = inner, seed

    def fetch(self, symbol, start=None, end=None):
        raw = self.inner.fetch(symbol, start, end)
        rng = np.random.default_rng(self.seed + 99)
        n = len(raw)
        drop = set(rng.choice(np.arange(5, n - 5), size=int(0.03 * n), replace=False).tolist())
        s = int(rng.integers(n // 4, 3 * n // 4))
        drop |= set(range(s, s + 20))
        raw = raw.iloc[[i for i in range(n) if i not in drop]].copy()
        pick = rng.choice(np.arange(len(raw)), size=max(1, int(0.005 * len(raw))), replace=False)
        factor = 1.0 + rng.choice([-1.0, 1.0], len(pick)) * rng.uniform(0.03, 0.08, len(pick))
        for col in ("open", "high", "low", "close"):  # révision COHÉRENTE de toute la barre (comme le ferait un fournisseur de données)
            if col in raw.columns:
                raw.iloc[pick, raw.columns.get_loc(col)] = raw.iloc[pick][col].to_numpy() * factor
        return raw


def build_world(scn: Scenario, seed: int, market: str = "crypto", symbol: str = "X"):
    """(jeu de données complet, jeu de données vu par le protocole, métadonnées). Le suivi ne voit que la fin du jeu complet."""
    uni = SyntheticUniverse(seed=seed, start=START, end=END)
    days = uni.days
    n_total = len(days)
    m = scn.monitor_bars
    t_lock = days[n_total - m - FINAL_BARS]
    t_mon = days[min(n_total - m, n_total - 1)]
    kw = {}
    if scn.change == "vanish_at_final":
        kw["trend_end"] = str(t_lock.date())
    elif scn.change == "flip_at_final":
        kw["trend_flip"] = str(t_lock.date())
    elif scn.change == "vanish_after":
        kw["trend_end"] = str(t_mon.date())
    elif scn.change == "flip_after":
        kw["trend_flip"] = str(t_mon.date())
    elif scn.change == "vol_at_final":
        kw.update(vol_shift_date=str(t_lock.date()), vol_shift_mult=SHIFT)
    spec = SynthSpec(market, 0.30, 0.55, 1.00, 0.15, scn.tail_df, trend_strength=scn.strength, trend_halflife=scn.halflife, gap_share=0.02,
                     start_price=100.0, **kw)
    conn: DataConnector = SyntheticConnector(uni, {symbol: spec})
    if scn.data_faults:
        conn = FaultyConnector(conn, seed)
    ds = load_dataset(conn, get_market(market), symbol, strict=False)
    n_proto = len(ds.bars) - m
    proto = dataclasses.replace(ds, bars=ds.bars.iloc[:n_proto])
    return ds, proto, {"n_total": int(len(ds.bars)), "n_proto": int(n_proto), "quality_ok": bool(ds.quality.ok)}


def _cost_grid(res, proto, contract, policy: ProtocolPolicy, mults=(1.0, 2.0, 4.0, 8.0, 16.0, 32.0)) -> dict:
    """Sharpe du modèle promu sur le test final quand les coûts RÉELS valent `m` fois ceux du modèle (inconnu du protocole)."""
    bars, market = proto.bars, proto.market
    t0 = bars.index[len(bars) - policy.final_test_bars]
    tgt = res.frame["target"].where(res.frame.index >= t0, 0.0)
    out = {}
    for m in mults:
        real = scenario_market(market, CostScenario("reel", trade_mult=m, holding_mult=m))
        net = run_backtest(bars, tgt, real, contract.label_spec().execution(), 1.0, policy.max_leverage).net
        out[str(m)] = float(sharpe_ratio(net[net.index >= t0], market.periods_per_year))
    return out


def monitoring_outcome(res, full, proto, contract) -> dict:
    """Suivi des barres POSTÉRIEURES à la validation : CUSUM (délai) et tests par fenêtre (dérive de relation, rendement net).

    La CUSUM est calibrée sur l'échantillon d'écarts de perte du test final. Les tests par fenêtre sont lus à la FIN de la période
    de suivi (fenêtre récente de 250 observations) : ce sont des diagnostics, pas des alarmes séquentielles.
    """
    bars, market = full.bars, full.market
    frame = score_bundle(res.bundle, bars, market)
    prep = prepare(full, contract)
    n0 = len(proto.bars)
    rows = np.flatnonzero((np.arange(len(bars)) >= n0) & prep.usable)
    p = frame["p_up_calibrated"].to_numpy(float)[rows]
    y = prep.y[rows]
    d = log_loss_vec(p, y) - log_loss_vec(prep.bench[rows], y)
    ref = res.report["final"]["monitor_reference"]
    pol = MonitorPolicy()
    out = cusum_check(d, ref, pol)
    if not out.get("available"):
        return {"available": False}
    ref_slope = res.report["final"]["calibration"]["calibration"]["slope"]["slope"]
    rel = relationship_drift(p, y, ref_slope, pol)
    bt = run_backtest(bars, frame["target"], market, contract.label_spec().execution(), 1.0, 1.0)
    net_m = bt.net[bt.net.index >= bars.index[n0]].to_numpy()
    ref_net = float(np.mean(ref["net_sample"])) if ref.get("net_sample") else 0.0
    nperf = net_performance_check(net_m, ref_net, pol)
    return {"available": True, "alarm": bool(out["alarm"]), "delay": out["first_alarm_index"], "n_monitor": int(len(d)),
            "relationship_drift": bool(rel.get("drift", False)), "net_deteriorated": bool(nperf.get("deteriorated", False))}


def run_world(scn: Scenario, seed: int, policy: ProtocolPolicy | None = None, market: str = "crypto") -> dict:
    policy = policy or ProtocolPolicy.fast(final_test_bars=FINAL_BARS)
    contract = PredictionContract(market, "X", horizon=1)
    t = time.time()
    rec = {"scenario": scn.name, "seed": int(seed)}
    try:
        full, proto, meta = build_world(scn, seed, market)
        rec.update(meta)
        res = run_protocol(proto, contract, policy, TrialLedger())
        rep = res.report
        rec.update(status=res.status, reasons=rep.get("reasons", []), final_opened=bool(rep.get("final_opened")),
                   chosen=rep.get("development", {}).get("selection", {}).get("chosen"),
                   dev_auc=(rep.get("development", {}).get("candidates", {}).get(rep.get("development", {}).get("selection", {}).get("chosen"), {}) or {}).get("auc"),
                   failed=(rep.get("final") or {}).get("failed", []))
        if rep.get("final_opened"):
            f = rep["final"]
            rec.update(final_sharpe=f["sharpe"]["sharpe"], final_auc=f["discrimination"]["auc"], mde_sharpe=f["power"]["mde_sharpe_annual"],
                       power_adequate=bool(f["power"]["adequate"]))
        if res.promoted:
            if scn.true_cost_mult != 1.0:
                grid = _cost_grid(res, proto, contract, policy)
                rec["cost_grid_sharpe"] = grid
                rec["true_cost_sharpe"] = grid[str(scn.true_cost_mult)] if str(scn.true_cost_mult) in grid else None
                rec["breakeven_cost_mult"] = max([float(m) for m, s in grid.items() if s > 0] or [0.0])
            if scn.monitor_bars:
                rec["monitor"] = monitoring_outcome(res, full, proto, contract)
    except Exception as exc:  # une erreur est ENREGISTRÉE et comptée, jamais ignorée
        rec.update(status="ERROR", error=f"{type(exc).__name__}: {exc}"[:300], reasons=["ERROR"], failed=[])
    rec["seconds"] = round(time.time() - t, 2)
    return rec


# ---------------------------------------------------------------------------
# Agrégation
# ---------------------------------------------------------------------------
def _rate(k: int, n: int) -> dict:
    lo, hi = clopper_pearson(k, n)
    return {"k": int(k), "n": int(n), "rate": (k / n) if n else float("nan"), "ci95": [lo, hi]}


def summarize_scenario(recs: list[dict], scn: Scenario) -> dict:
    n = len(recs)
    ok = [r for r in recs if r["status"] != "ERROR"]
    status = {s: sum(r["status"] == s for r in recs) for s in ("PROMOTE", "KEEP_CHAMPION", "NO_CHAMPION", "INSUFFICIENT_EVIDENCE", "ERROR")}
    promoted = [r for r in ok if r["status"] == "PROMOTE"]
    opened = [r for r in ok if r.get("final_opened")]
    fails: dict[str, int] = {}
    for r in opened:
        if r["status"] != "PROMOTE":
            for c in r.get("failed", []):
                fails[c] = fails.get(c, 0) + 1
    out = {"scenario": scn.name, "title": scn.title, "truth": scn.truth, "note": scn.note, "n_worlds": n, "status_counts": status,
           "promote_rate": _rate(len(promoted), len(ok)), "final_test_opened_rate": _rate(len(opened), len(ok)),
           "blocking_criteria_among_opened_not_promoted": dict(sorted(fails.items(), key=lambda kv: -kv[1])),
           "mean_dev_auc": float(np.nanmean([r["dev_auc"] for r in ok if r.get("dev_auc") is not None])) if any(r.get("dev_auc") is not None for r in ok) else None,
           "low_power_rate": _rate(sum("LOW_POWER" in r.get("reasons", []) for r in ok), len(ok)),
           "mean_seconds": float(np.mean([r["seconds"] for r in recs])) if recs else None}
    out["rate_name"] = {"effect": "détection (puissance)", "effect_then_lost": "promotion légitime (l'effet existe pendant la validation, puis disparaît)"}.get(scn.truth, "fausse promotion")
    out["worlds_needed_for_1pct_bound_with_zero_events"] = worlds_needed_for_rate_bound(0.01)
    out["worlds_needed_for_plus_minus_5pts"] = worlds_needed_for_halfwidth(max(min(out["promote_rate"]["rate"], 0.99), 0.01) if n else 0.5, 0.05)
    if scn.true_cost_mult != 1.0:
        unsafe = [r for r in promoted if r.get("true_cost_sharpe") is not None and r["true_cost_sharpe"] <= 0]
        out["unsafe_promotions_true_net_sharpe_le_0"] = _rate(len(unsafe), len(ok))
        be = [r["breakeven_cost_mult"] for r in promoted if r.get("breakeven_cost_mult") is not None]
        out["breakeven_cost_multiple_of_promoted"] = ({"median": float(np.median(be)), "min": float(min(be)), "n": len(be),
                                                         "grid": "plus grand multiple testé (1, 2, 4, 8, 16, 32) avec Sharpe > 0"} if be else None)
    if scn.monitor_bars:
        mons = [r["monitor"] for r in promoted if r.get("monitor", {}).get("available")]
        alarms = [m for m in mons if m["alarm"]]
        delays = [m["delay"] for m in alarms if m.get("delay") is not None]
        out["monitoring"] = {"n_promoted_with_monitor": len(mons), "alarm_rate": _rate(len(alarms), len(mons)),
                             "relationship_drift_flag_rate": _rate(sum(x["relationship_drift"] for x in mons), len(mons)),
                             "net_deterioration_flag_rate": _rate(sum(x["net_deteriorated"] for x in mons), len(mons)),
                             "delay_bars": {"median": float(np.median(delays)), "p25": float(np.quantile(delays, 0.25)), "p75": float(np.quantile(delays, 0.75)),
                                            "n": len(delays)} if delays else None,
                             "censored_no_alarm_within_monitor": len(mons) - len(alarms), "monitor_bars": scn.monitor_bars,
                             "reading": ("fausses alarmes quand l'avantage persiste" if scn.change == "none" else "délai (en barres) entre le changement et l'alarme")}
    return out


def read_records(directory: pathlib.Path, name: str) -> list[dict]:
    f = directory / f"records_{name}.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()] if f.exists() else []


def run_plan(plan: dict[str, int], out: str | pathlib.Path, policy: ProtocolPolicy | None = None, resume: bool = True, verbose: bool = True) -> dict:
    """Exécute le plan (scénario → nombre de mondes) ; chaque monde est écrit dès qu'il est terminé (reprise possible)."""
    warnings.simplefilter("ignore")
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    policy = policy or ProtocolPolicy.fast(final_test_bars=FINAL_BARS)
    for name, n_target in plan.items():
        scn = SCENARIOS[name]
        done = read_records(out, name) if resume else []
        have = {r["seed"] for r in done}
        path = out / f"records_{name}.jsonl"
        if not resume and path.exists():
            path.unlink()
        t0 = time.time()
        with open(path, "a", encoding="utf-8") as fh:
            for i in range(n_target):
                seed = SEED0 + i
                if seed in have:
                    continue
                fh.write(json.dumps(run_world(scn, seed, policy), default=float) + "\n")
                fh.flush()
                if verbose and (i + 1) % 25 == 0:
                    print(f"  {name}: {i + 1}/{n_target} mondes ({time.time() - t0:.0f}s)", flush=True)
    summary = summarize_all(out)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return summary


def summarize_all(directory: str | pathlib.Path) -> dict:
    directory = pathlib.Path(directory)
    res = {}
    for name, scn in SCENARIOS.items():
        recs = read_records(directory, name)
        if recs:
            res[name] = summarize_scenario(recs, scn)
    from . import __version__
    from .registry import code_fingerprint

    rec_fp = directory / "records_code_fingerprint.txt"
    return {"package_version": __version__, "code_fingerprint": code_fingerprint(),
            "records_code_fingerprint": rec_fp.read_text().strip() if rec_fp.exists() else None, "protocol_code_version": __import__("mmlab.protocol", fromlist=["x"]).PROTOCOL_CODE_VERSION,
            "generator": "synthétique, marché quotidien 7j/7 de type cryptomonnaie, un actif", "start": START, "end": END, "final_test_bars": FINAL_BARS,
            "policy": ProtocolPolicy.fast(final_test_bars=FINAL_BARS).as_dict(), "seed0": SEED0, "scenarios": res,
            "limits": ["mondes synthétiques : ces taux décrivent le protocole, pas des marchés réels", "un seul actif : les corrélations ne sont pas simulées",
                       "politique allégée (modèles : régression logistique et arbres extrêmement aléatoires)"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--worlds", default=",".join(f"{k}={v}" for k, v in DEFAULT_PLAN.items()), help="plan : scénario=nombre,… (défaut : plan complet)")
    ap.add_argument("--out", default="sortie_mc")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args(argv)
    if a.summarize_only:
        s = summarize_all(a.out)
        pathlib.Path(a.out, "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        return 0
    plan = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.worlds.split(",") if kv}
    unknown = [k for k in plan if k not in SCENARIOS]
    if unknown:
        raise SystemExit(f"scénario(s) inconnu(s) : {unknown} ; disponibles : {list(SCENARIOS)}")
    run_plan(plan, a.out, resume=not a.no_resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
