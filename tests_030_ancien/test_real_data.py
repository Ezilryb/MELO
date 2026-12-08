"""Lot 2 — données réelles : importation traçable, point-in-time, biais de survie, audit.

AUCUNE donnée de marché réelle n'est utilisée : les fichiers sont fabriqués à la volée à partir du générateur SYNTHÉTIQUE, dans le
FORMAT de chaque fournisseur (nom « FIXTURE_SYNTHETIC_… »). Ces tests vérifient l'analyse, la traçabilité et les garde-fous,
pas la qualité de données réelles.
"""
import json
import pathlib
import tempfile

import numpy as np
import pandas as pd

from mmlab.data import SyntheticConnector, SyntheticUniverse, load_dataset
from mmlab.markets import get_market
from mmlab.stats import minimum_detectable_sharpe
from mmlab.real_data import (AvailabilityRule, Universe, VintageSeries, as_of_dataset, audit_dataset, availability, ingest, parse_file, rebuild_dataset,
                             verify_manifest, write_data_audit)
from mmlab.real_data.point_in_time import DEFAULT_RULES, UniverseMember


def _raw(symbol, start="2015-01-01", end="2017-12-31", seed=7):
    return SyntheticConnector(SyntheticUniverse(seed=seed, start=start, end=end)).fetch(symbol)


def _tmp():
    return pathlib.Path(tempfile.mkdtemp(prefix="mmlab_rd_"))


def write_yahoo(path, raw, with_dividends=True):
    r = raw.copy()
    r["split"] = 1.0
    div = r["dividend"].fillna(0.0)
    prev = r["close"].shift(1)
    f = (1.0 - div / prev).where(div > 0, 1.0).fillna(1.0)
    factor = f.shift(-1).fillna(1.0)[::-1].cumprod()[::-1]  # facteur au jour t = produit des facteurs des ex-dates STRICTEMENT postérieures (rétroactif)
    df = pd.DataFrame({"Date": r.index.strftime("%Y-%m-%d"), "Open": r["open"], "High": r["high"], "Low": r["low"], "Close": r["close"],
                       "Adj Close": r["close"] * factor, "Volume": r["volume"]})
    if with_dividends:
        df["Dividends"] = div.to_numpy()
        df["Stock Splits"] = 0.0
    df.to_csv(path, index=False)
    return r, factor


def write_binance(path, raw, funding_path=None):
    ms = raw.index.as_unit("ms").astype("int64").to_numpy()  # millisecondes, quelle que soit la résolution interne de l'index
    df = pd.DataFrame({"t": ms, "o": raw["open"], "h": raw["high"], "l": raw["low"], "c": raw["close"], "v": raw["volume"], "ct": ms + 86_399_999,
                       "qv": 0.0, "n": 1, "tb": 0.0, "tq": 0.0, "ig": 0})
    df.to_csv(path, index=False, header=False)
    if funding_path is not None:
        rows = []
        for ts, fnd in raw["funding"].items():
            for k in range(3):  # trois règlements de financement par jour
                rows.append((int(ts.value // 10**6) + k * 8 * 3_600_000, float(fnd) / 3.0))
        pd.DataFrame(rows, columns=["calcTime", "fundingRate"]).to_csv(funding_path, index=False)


def test_each_format_parses_to_the_standard_schema_and_states_its_assumptions():
    d = _tmp()
    eq, cr, fx = _raw("EQ_ETF"), _raw("CRYPTO_TREND_CTRL"), _raw("FX_PAIR")
    write_yahoo(d / "FIXTURE_SYNTHETIC_yahoo.csv", eq)
    write_binance(d / "FIXTURE_SYNTHETIC_binance.csv", cr, d / "FIXTURE_SYNTHETIC_funding.csv")
    pd.DataFrame({"Gmt time": fx.index.strftime("%d.%m.%Y %H:%M:%S.000"), "bid_open": fx["open"] - fx["spread"] / 2, "bid_high": fx["high"] - fx["spread"] / 2,
                  "bid_low": fx["low"] - fx["spread"] / 2, "bid_close": fx["close"] - fx["spread"] / 2, "ask_open": fx["open"] + fx["spread"] / 2,
                  "ask_high": fx["high"] + fx["spread"] / 2, "ask_low": fx["low"] + fx["spread"] / 2, "ask_close": fx["close"] + fx["spread"] / 2,
                  "volume": fx["volume"]}).to_csv(d / "FIXTURE_SYNTHETIC_fx.csv", index=False)
    cases = {"yahoo": (d / "FIXTURE_SYNTHETIC_yahoo.csv", {}), "binance_klines": (d / "FIXTURE_SYNTHETIC_binance.csv", {"funding_file": d / "FIXTURE_SYNTHETIC_funding.csv"}),
             "fx_bidask": (d / "FIXTURE_SYNTHETIC_fx.csv", {"dayfirst": True})}
    for fmt, (path, opts) in cases.items():
        raw, notes = parse_file(path, fmt, **opts)
        assert str(raw.index.tz) == "UTC" and raw.index.is_monotonic_increasing, fmt
        assert {"open", "high", "low", "close"} <= set(raw.columns), fmt
        assert notes and any("format" in n or "analyseur" in n for n in notes) and any("fuseau" in n.lower() or "UTC" in n for n in notes), (fmt, notes)
    raw, notes = parse_file(*[cases["binance_klines"][0]], "binance_klines", funding_file=cases["binance_klines"][1]["funding_file"]) if False else parse_file(
        cases["binance_klines"][0], "binance_klines", funding_file=cases["binance_klines"][1]["funding_file"])
    assert np.allclose(raw["funding"].to_numpy(), cr["funding"].to_numpy(), atol=1e-12)  # le financement quotidien = somme des trois règlements
    fxp, _ = parse_file(cases["fx_bidask"][0], "fx_bidask", dayfirst=True)
    assert np.allclose(fxp["close"], fx["close"]) and np.allclose(fxp["spread"], fx["spread"])  # milieu bid/ask et spread reconstruits
    try:
        parse_file(d / "x.csv", "inconnu")
        raise AssertionError("format inconnu accepté")
    except ValueError as exc:
        assert "format inconnu" in str(exc)


def test_yahoo_adjustment_modes_never_double_adjust():
    d = _tmp()
    eq = _raw("EQ_ETF")
    write_yahoo(d / "FIXTURE_SYNTHETIC_a.csv", eq, with_dividends=True)
    write_yahoo(d / "FIXTURE_SYNTHETIC_b.csv", eq, with_dividends=False)
    pipe, notes_p = parse_file(d / "FIXTURE_SYNTHETIC_a.csv", "yahoo")
    prov, notes_v = parse_file(d / "FIXTURE_SYNTHETIC_b.csv", "yahoo")
    assert "dividend" in pipe.columns and "dividend" not in prov.columns  # un seul des deux ajustements est appliqué
    assert any("non réappliqués" in n for n in notes_p) and any("RÉTROACTIF" in n for n in notes_v)
    mk = get_market("equity")
    r_pipe = np.log(mk.normalize(pipe)["close"]).diff().dropna()  # le moteur applique le rendement total
    r_prov = np.log(mk.normalize(prov)["close"]).diff().dropna()  # le fournisseur l'a déjà fait
    assert np.allclose(r_pipe.to_numpy(), r_prov.to_numpy(), atol=1e-9)  # mêmes rendements : aucun double ajustement


def test_ingest_keeps_the_raw_file_under_its_hash_and_the_manifest_rebuilds_the_dataset():
    d, store = _tmp(), _tmp()
    write_binance(d / "FIXTURE_SYNTHETIC_btc.csv", _raw("CRYPTO_TREND_CTRL"))
    res = ingest(d / "FIXTURE_SYNTHETIC_btc.csv", "FIXTURE_BTC", "crypto", "binance_klines", source="export de test synthétique",
                 license_note="données synthétiques : aucune restriction", store_dir=store, collected_at="2026-11-01T00:00:00+00:00")
    m = res["manifest"]
    stored = store / m["raw"]["stored_path"]
    assert stored.exists() and m["raw"]["sha256"][:16] in stored.name and m["raw"]["n_rows"] == len(res["dataset"].bars)
    for key in ("source", "license_note", "collected_at_utc", "parser", "cleaning", "quality", "dataset", "package_version", "reproduce"):
        assert key in m, key
    assert json.loads(res["manifest_path"].read_text(encoding="utf-8"))["dataset"]["data_hash"] == res["dataset"].data_hash
    assert rebuild_dataset(m, store).data_hash == res["dataset"].data_hash  # reconstruction à l'identique depuis le seul fichier brut
    ok = verify_manifest(res["manifest_path"], store)
    assert ok["ok"] and ok["raw_sha256_ok"] and ok["dataset_hash_reproduced"]
    with open(stored, "a", encoding="utf-8") as fh:  # le fichier brut est altéré après coup
        fh.write("1,2,3,4,5,6,7,8,9,10,11,12\n")
    bad = verify_manifest(res["manifest_path"], store)
    assert not bad["ok"] and not bad["raw_sha256_ok"] and any("modifié" in x for x in bad["differences"])
    gone = _tmp()
    assert not verify_manifest(res["manifest_path"], gone)["raw_file_exists"]


def test_the_parser_reports_disorder_and_duplicates_instead_of_fixing_them_silently():
    d = _tmp()
    raw = _raw("EQ_ETF").iloc[:300]
    messy = pd.concat([raw.iloc[100:], raw.iloc[:100], raw.iloc[50:52]])  # désordre + deux horodatages en double
    pd.DataFrame({"Date": messy.index.strftime("%Y-%m-%d"), "Open": messy["open"], "High": messy["high"], "Low": messy["low"], "Close": messy["close"],
                  "Volume": messy["volume"]}).to_csv(d / "FIXTURE_SYNTHETIC_messy.csv", index=False)
    out, notes = parse_file(d / "FIXTURE_SYNTHETIC_messy.csv", "yahoo", adjust="none")
    joined = " ".join(notes)
    assert "non trié" in joined and "en double" in joined and out.index.is_monotonic_increasing
    assert int(out.index.duplicated().sum()) == 2  # les doublons sont CONSERVÉS pour que le nettoyage les traite et les rapporte
    res = ingest(d / "FIXTURE_SYNTHETIC_messy.csv", "FIXTURE_MESSY", "equity", "yahoo", "test", "synthétique", _tmp(), options={"adjust": "none"})
    assert any("doublon" in a.lower() for a in res["dataset"].cleaning)


def test_point_in_time_availability_hides_bars_that_were_not_yet_published():
    ds = load_dataset(SyntheticConnector(SyntheticUniverse(seed=7, start="2015-01-01", end="2016-12-31")), get_market("equity"), "EQ_ETF")
    day = ds.bars.index[300]
    rule = DEFAULT_RULES["equity"]  # clôture 21:00 UTC + 30 min
    avail = availability(ds.bars.index, rule)
    assert avail[300] == day.floor("D") + pd.Timedelta(hours=21, minutes=30)
    before = as_of_dataset(ds, day.floor("D") + pd.Timedelta(hours=20))  # séance en cours : la barre du jour n'existe pas encore
    after = as_of_dataset(ds, day.floor("D") + pd.Timedelta(hours=22))
    assert before.bars.index[-1] < day and after.bars.index[-1] == day
    assert before.data_hash != after.data_hash
    crypto = AvailabilityRule(None, "5min")  # barre de 24 h : connue le lendemain à 00:05
    idx = pd.DatetimeIndex([pd.Timestamp("2020-03-10", tz="UTC")])
    assert availability(idx, crypto)[0] == pd.Timestamp("2020-03-11 00:05", tz="UTC")


def test_revised_series_expose_only_the_value_known_at_each_date():
    v = VintageSeries("indice_macro")
    v.add("2020-01-31", "2020-02-15", 100.0)  # première publication
    v.add("2020-01-31", "2020-03-15", 104.0)  # révision
    v.add("2020-02-29", "2020-03-15", 101.0)
    early = v.as_of("2020-02-20")
    assert list(early.index) == [pd.Timestamp("2020-01-31")] and early.iloc[0] == 100.0  # on ne voit PAS la révision du futur
    late = v.as_of("2020-04-01")
    assert late.loc[pd.Timestamp("2020-01-31")] == 104.0 and len(late) == 2
    assert v.first_release().iloc[0] == 100.0 and v.latest().iloc[0] == 104.0
    rep = v.revision_report()
    assert rep["n_revised"] == 1 and abs(rep["share_revised"] - 0.5) < 1e-12 and rep["max_abs_revision"] == 4.0


def test_survivorship_report_flags_missing_removed_assets_and_unrecorded_stops():
    full = load_dataset(SyntheticConnector(SyntheticUniverse(seed=7, start="2015-01-01", end="2016-12-31")), get_market("equity"), "EQ_ETF")
    stopped = load_dataset(SyntheticConnector(SyntheticUniverse(seed=8, start="2015-01-01", end="2016-12-31")), get_market("equity"), "EQ_ETF")
    import dataclasses

    stopped = dataclasses.replace(stopped, bars=stopped.bars.iloc[:-60])
    uni = Universe("test", [UniverseMember("A", "2015-01-01"), UniverseMember("B", "2015-01-01"),
                            UniverseMember("FAILLI", "2015-01-01", "2016-03-01", "delisting"), UniverseMember("C", "2015-01-01", "2016-06-01", "merger", -0.02)])
    rep = uni.survivorship_report({"A": full, "B": stopped})
    assert rep["survivorship_risk"] == "ÉLEVÉ"
    assert "FAILLI" in rep["removed_without_data"] and "FAILLI" in rep["removed_without_terminal_return"]
    assert [x["symbol"] for x in rep["series_stopped_without_recorded_exit"]] == ["B"]
    assert uni.active("2016-04-01") == ["A", "B", "C"] and uni.active("2015-06-01") == ["A", "B", "FAILLI", "C"]
    clean = Universe("sans_sortie", [UniverseMember("A", "2015-01-01")]).survivorship_report({"A": full})
    assert any("suspect" in n for n in clean["notes"])  # aucune sortie sur des années : le rapport le signale


def test_audit_blocks_undocumented_or_too_short_data_and_states_the_detectable_effect():
    ds = load_dataset(SyntheticConnector(SyntheticUniverse(seed=7, start="2012-01-02", end="2021-12-31")), get_market("crypto"), "CRYPTO_BTC")
    undoc = audit_dataset(ds, manifest=None)
    assert undoc["verdict"] == "NON_UTILISABLE" and any("provenance" in b for b in undoc["blocking"])
    syn = audit_dataset(ds, manifest=None, synthetic=True)
    assert syn["verdict"] == "SYNTHETIQUE" and any("ne prouve rien" in x for x in syn["notes"])
    suf = syn["sufficiency"]
    assert suf["protocol_feasible"] and "hasard" in suf["reading"]
    assert abs(suf["mde_sharpe_best_case"] - minimum_detectable_sharpe(500, 365)) < 1e-9 and 2.0 < suf["mde_sharpe_best_case"] < 2.2  # 500 barres, 365 périodes/an
    short = load_dataset(SyntheticConnector(SyntheticUniverse(seed=7, start="2019-01-01", end="2020-12-31")), get_market("crypto"), "CRYPTO_BTC")
    a = audit_dataset(short, manifest=None, synthetic=True)
    assert not a["sufficiency"]["protocol_feasible"] and any("nécessaires au protocole" in b for b in a["blocking"])


def test_write_data_audit_produces_a_readable_report_and_a_machine_readable_file():
    d, store = _tmp(), _tmp()
    write_binance(d / "FIXTURE_SYNTHETIC_btc.csv", _raw("CRYPTO_TREND_CTRL", "2012-01-02", "2021-12-31"))
    res = ingest(d / "FIXTURE_SYNTHETIC_btc.csv", "FIXTURE_BTC", "crypto", "binance_klines", "export de test synthétique", "aucune restriction (synthétique)", store)
    a = audit_dataset(res["dataset"], res["manifest"], universe_report=None)
    assert a["verdict"] == "UTILISABLE_AVEC_RESERVES" and a["provenance"]["raw_sha256"] == res["manifest"]["raw"]["sha256"]
    assert any("univers non fourni" in r for r in a["reserves"]) and any("coûts" in r for r in a["reserves"])
    html_path, json_path = write_data_audit(d / "out", [a])
    html = html_path.read_text(encoding="utf-8")
    for needle in ("Provenance", "SHA-256", "Disponibilité", "Biais de survie", "Coûts supposés", "suffit-elle à conclure", "Non modélisé"):
        assert needle in html, needle
    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["identification"]["data_hash"] == res["dataset"].data_hash


def test_a_file_marked_synthetic_is_flagged_by_the_audit_even_when_imported_through_the_real_path():
    d, store = _tmp(), _tmp()
    write_binance(d / "FIXTURE_SYNTHETIC_btc.csv", _raw("CRYPTO_TREND_CTRL", "2012-01-02", "2021-12-31"))
    res = ingest(d / "FIXTURE_SYNTHETIC_btc.csv", "FIXTURE_BTC", "crypto", "binance_klines", "test", "synthétique", store, synthetic=True)
    assert res["manifest"]["synthetic"] is True
    a = audit_dataset(res["dataset"], res["manifest"])  # le manifeste fait foi : pas besoin de repasser l'indicateur
    assert a["verdict"] == "SYNTHETIQUE" and any("ne prouve rien" in x for x in a["notes"])
    real = ingest(d / "FIXTURE_SYNTHETIC_btc.csv", "FIXTURE_BTC2", "crypto", "binance_klines", "test", "synthétique", store)
    assert real["manifest"]["synthetic"] is False and audit_dataset(real["dataset"], real["manifest"])["verdict"] == "UTILISABLE_AVEC_RESERVES"
