"""Tests des règles par marché et des contrôles qualité."""
import numpy as np
import pandas as pd

from mmlab.data import SyntheticConnector, SyntheticUniverse, check_bars, clean_bars
from mmlab.markets import get_market


def _universe():
    u = SyntheticUniverse(seed=3, start="2018-01-01", end="2021-12-31")
    return u, SyntheticConnector(u)


def test_equity_corporate_actions_are_recovered():
    u, c = _universe()
    adj, _ = u.simulate("EQ_ETF")
    raw, mk = c.fetch("EQ_ETF"), get_market("equity")
    assert "rendements_extremes" in {i.code for i in check_bars(raw, mk).issues}  # le fractionnement brut est visible
    norm = mk.normalize(raw)
    assert np.allclose(norm["close"], adj["close"], rtol=1e-9)  # les prix ajustés retrouvent la série vraie
    assert "rendements_extremes" not in {i.code for i in check_bars(norm, mk).issues}


def test_futures_continuous_series_has_no_roll_gap():
    u, c = _universe()
    bars = get_market("futures").normalize(c.fetch("FUT_INDEX"))
    spot, _ = u.simulate("FUT_INDEX")
    spot_ret = np.log(spot["close"].reindex(bars.index)).diff()
    assert int(bars["roll"].sum()) == bars["contract"].nunique() - 1
    assert (np.log(bars["close"]).diff() - spot_ret).abs().max() < 1e-3  # seulement le portage quotidien
    assert (np.log(bars["close_raw"]).diff() - spot_ret).abs().max() > 3e-3  # sans ajustement : saut au roulement


def test_quality_checks_and_cleaning():
    idx = pd.date_range("2020-01-01", periods=300, freq="B", tz="UTC")
    close = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 300)))
    bars = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": 1e6}, index=idx)
    mk = get_market("equity")
    assert check_bars(bars, mk).ok
    bad = bars.copy()
    bad.iloc[10, bad.columns.get_loc("high")] = bad.iloc[10]["low"] * 0.5
    bad.iloc[20, bad.columns.get_loc("close")] = np.nan
    bad = pd.concat([bad, bad.iloc[[30]]]).sort_index()
    codes = {i.code for i in check_bars(bad, mk).issues}
    assert {"ohlc_incoherent", "valeurs_manquantes", "horodatages_dupliques"} <= codes
    naive = bars.copy()
    naive.index = naive.index.tz_localize(None)
    assert "index_sans_fuseau" in {i.code for i in check_bars(naive, mk).issues}
    cleaned, actions = clean_bars(bad)
    assert cleaned.index.is_unique and cleaned["close"].notna().all() and actions


def test_market_specific_costs():
    idx = pd.date_range("2024-01-01", periods=10, freq="B", tz="UTC")  # lundi 1er janvier : l'indice 4 est un vendredi
    held = pd.Series([1, 1, 1, -1, -1, 0, 0, 0, 0, 0.0], index=idx)
    base = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0}, index=idx)
    hc = get_market("equity", borrow_bps_annual=252.0).holding_cost_rate(base, held)  # 1 bp par barre
    assert np.isclose(hc.iloc[3], 1e-4) and hc.iloc[0] == 0  # emprunt : positions courtes seulement
    hc = get_market("crypto").holding_cost_rate(base.assign(funding=0.001), held)
    assert hc.iloc[0] > 0 and hc.iloc[3] < 0  # funding positif : les longs paient, les courts reçoivent
    hc = get_market("fx", swap_markup_bps_annual=0.0).holding_cost_rate(base.assign(carry=0.0365), held)
    assert np.isclose(hc.iloc[4], 3 * hc.iloc[3]) and hc.iloc[3] > 0  # le week-end compte pour 3 jours
    fu = get_market("futures")
    b = base.assign(close_raw=4000.0, roll=0.0)
    b.iloc[2, b.columns.get_loc("roll")] = 1.0
    side = (1.0 + (0.5 + 0.5) * 0.25 * 50) / (4000 * 50)
    assert np.allclose(fu.trade_cost_rate(b), side)
    rc = fu.roll_cost_rate(b)
    assert rc.iloc[2] > 0 and (rc.drop(rc.index[2]) == 0).all()  # coût de roulement seulement aux dates de roulement
