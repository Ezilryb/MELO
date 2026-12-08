"""Protocole multi-actifs (panel) : contrôles positif et négatif, absence de fuite, univers, verrou du test final, scoring hors univers."""
import functools

import numpy as np
from helpers030 import replace_future

from mmlab.data import SyntheticConnector, SyntheticUniverse, SynthSpec, load_dataset
from mmlab.markets import get_market
from mmlab.panel import PanelPolicy, build_panel, run_panel, score_panel_bundle, write_report
from mmlab.labeling import PredictionContract
from mmlab.validation import TrialLedger

CONTRACT = PredictionContract("crypto", "", horizon=1)
LONG = PanelPolicy.fast(final_test_bars=1000)
CRITERIA = {"data_sufficient", "discrimination", "calibration", "cross_section_ic", "net_sharpe", "dsr", "beats_passive", "beats_rule",
            "adverse_costs", "tail_risk", "stability", "breadth", "looks"}


def universe(strength, n=8, seed=7, start="2013-01-02", end="2022-12-31", starts=None, extra=None):
    uni = SyntheticUniverse(seed=seed, start=start, end=end)
    specs = {f"C{i:02d}": SynthSpec("crypto", 0.30, 0.55, 1.00, 0.15, 3.5, trend_strength=strength, trend_halflife=20, gap_share=0.02, start_price=100.0) for i in range(n)}
    specs.update(extra or {})
    con, m = SyntheticConnector(uni, specs), get_market("crypto")
    return {s: load_dataset(con, m, s, start=(starts or {}).get(s)) for s in specs}


@functools.lru_cache(maxsize=1)
def _promoted():
    ds = universe(0.5, start="2008-01-02")
    return ds, run_panel(ds, CONTRACT, LONG)


def test_a_strong_common_effect_is_promoted_with_every_criterion_reported():
    ds, r = _promoted()
    assert r.status == "PROMOTE" and r.promoted and r.bundle is not None and r.report["final_opened"]
    crit = {c["id"]: c for c in r.report["final"]["criteria"]}
    assert set(crit) == CRITERIA and all(c["passed"] for c in crit.values())
    f = r.report["final"]
    assert len(f["per_asset"]) == 8 and {"passif", "cash", "regle_simple"} <= set(f["references"])
    assert "modèle de distribution des rendements" in " ".join(r.report["not_covered"])


def test_null_worlds_are_never_promoted():
    for seed in range(21, 27):
        r = run_panel(universe(0.0, seed=seed), CONTRACT, PanelPolicy.fast())
        assert r.status != "PROMOTE", (seed, r.status)
        if not r.report["final_opened"]:
            assert r.ledger.openings("panel:crypto") == [] and r.bundle is None


def test_the_future_never_changes_development_results():
    ds, r = _promoted()
    ds2 = {s: replace_future(d, len(d.bars) - 1000, mode="reverse") for s, d in ds.items()}
    r2 = run_panel(ds2, CONTRACT, LONG)
    for c, m in r.report["development"]["candidates"].items():
        assert abs(m["auc"] - r2.report["development"]["candidates"][c]["auc"]) < 1e-12
        assert abs(m["gain_logloss"] - r2.report["development"]["candidates"][c]["gain_logloss"]) < 1e-12


def test_the_final_test_cannot_be_reopened_even_with_another_universe():
    ds, r = _promoted()
    again = run_panel({k: v for k, v in list(ds.items())[:6]}, CONTRACT, LONG, ledger=r.ledger)
    assert again.status == "INSUFFICIENT_EVIDENCE" and "LOCKED_TEST_BLOCKED" in again.report["reasons"]


def test_short_history_assets_are_excluded_with_a_reason_and_late_listings_are_kept():
    tiny = {"TINY": SynthSpec("crypto", 0.3, 0.55, 1.0, 0.15, 3.5, gap_share=0.02, start_price=100.0)}
    ds = universe(0.5, start="2008-01-02", starts={"C07": "2021-09-01", "TINY": "2022-06-01"}, extra=tiny)
    pp = build_panel(ds, CONTRACT, LONG)
    assert "TINY" in pp.excluded and "historique trop court" in pp.excluded["TINY"]
    assert "C07" in pp.symbols and pp.usable[pp.symbols.index("C07")].sum() >= 300
    assert not pp.usable[pp.symbols.index("C07"), : np.flatnonzero(pp.usable[pp.symbols.index("C07")])[0]].any()


def test_a_bundle_scores_any_asset_and_the_report_is_written(tmp_path=None):
    import tempfile
    ds, r = _promoted()
    out = score_panel_bundle(r.bundle, ds["C00"].bars, ds["C00"].market)
    assert {"p_up_calibrated", "base_rate_known", "edge", "target"} <= set(out.columns) and out["p_up_calibrated"].dropna().between(0, 1).all()
    assert out["target"].abs().max() <= 1.0 + 1e-9
    with tempfile.TemporaryDirectory() as d:
        paths = write_report(r, d)
        assert all(__import__("pathlib").Path(p).exists() for p in paths.values())
        import json
        v = json.loads(open(paths["summary"], encoding="utf-8").read())  # structure lue par l'interface (page Entraînement)
        assert v["status"] == "PROMOTE" and v["criteria"][0]["value"]["n_test"] >= 250 and "brier_skill" in v["final"]["calibration"]
        assert "development" in json.loads(open(paths["training"], encoding="utf-8").read())
