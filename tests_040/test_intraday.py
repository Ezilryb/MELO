"""Bougies de 4 heures : un second modèle crypto, en parallèle du quotidien, sans jamais mélanger les deux durées de barre."""
import unittest

import helpers040 as H
import numpy as np

from mmlab import feature_engineering as fe
from mmlab.feature_engineering import model_key
from mmlab.labeling import LabelSpec, PredictionContract
from mmlab.markets import get_market
from mmlab.model_registry import ModelRegistry
from mmlab.panel import load_panel, make_splits
from mmlab.predict import PredictionEngine
from mmlab.protocol import ProtocolPolicy, min_bars_for
from mmlab.real_data import audit_dataset, ingest, rebuild_dataset
from mmlab.registry import PaperLedger
from mmlab.synthetic import make_asset, make_universe, write_klines


def store_4h(n_assets=8, signal=0.0, seed=5, min_bars=2800, max_bars=3400):
    root = H.tmpdir()
    files = make_universe(root / "dl", n_assets, signal=signal, seed=seed, min_bars=min_bars, max_bars=max_bars, bar_hours=4.0)
    store = root / "store"
    for sym, f in files:
        ingest(f, sym, "crypto4h", "binance_klines", "test", "aucune", store, synthetic=True)
    return root, store, [s for s, _ in files]


class TestMarketAndQuality(unittest.TestCase):
    def test_the_4h_market_is_a_separate_market(self):
        m = get_market("crypto4h")
        self.assertEqual((m.name, m.bar_hours, m.periods_per_year, m.bars_per_day), ("crypto4h", 4.0, 2190, 6.0))
        self.assertEqual(get_market("crypto").bar_hours, 24.0)
        self.assertEqual(model_key("crypto4h", "X", LabelSpec()), "crypto4h_POOL_h1d1o")
        self.assertNotEqual(model_key("crypto4h", "X", LabelSpec()), model_key("crypto", "X", LabelSpec()))
        self.assertEqual(min_bars_for(m, ProtocolPolicy()), 300)  # plus d'échauffement qu'en quotidien
        self.assertEqual(min_bars_for(get_market("crypto"), ProtocolPolicy()), 160)

    def test_daily_candles_cannot_be_imported_as_4h_nor_the_reverse(self):
        root = H.tmpdir()
        daily = write_klines(make_asset(1, 800, "2022-01-01"), root / "D_1d.csv")
        r = ingest(daily, "DAILYUSDT", "crypto4h", "binance_klines", "t", "t", root / "s1", synthetic=False)
        self.assertFalse(r["dataset"].quality.ok)
        a = audit_dataset(r["dataset"], r["manifest"])
        self.assertEqual(a["verdict"], "NON_UTILISABLE")
        self.assertTrue(any("frequence_incorrecte" in b and "attend des bougies de 4 h" in b for b in a["blocking"]), a["blocking"])
        h4 = write_klines(make_asset(2, 3000, "2023-01-01", bar_hours=4.0), root / "H_4h.csv", 4.0)
        r2 = ingest(h4, "H4USDT", "crypto", "binance_klines", "t", "t", root / "s2", synthetic=False)
        self.assertFalse(r2["dataset"].quality.ok)
        self.assertTrue(any("attend des bougies de 24 h" in b for b in audit_dataset(r2["dataset"], r2["manifest"])["blocking"]))

    def test_missing_bars_are_detected_at_the_bar_level(self):
        root = H.tmpdir()
        df = make_asset(3, 3000, "2023-01-01", bar_hours=4.0)
        holes = df.drop(df.index[1000:1300])  # 300 barres (50 jours) manquantes
        f = write_klines(holes, root / "G_4h.csv", 4.0)
        r = ingest(f, "GAPUSDT", "crypto4h", "binance_klines", "t", "t", root / "s", synthetic=False)
        codes = [i.code for i in r["dataset"].quality.issues]
        self.assertIn("trous_barres", codes)  # le trou est vu au niveau de la BARRE (pas seulement du jour)
        self.assertFalse(r["dataset"].quality.ok)

    def test_a_clean_4h_series_passes(self):
        root = H.tmpdir()
        f = write_klines(make_asset(4, 3000, "2023-01-01", bar_hours=4.0), root / "OK_4h.csv", 4.0)
        r = ingest(f, "OKUSDT", "crypto4h", "binance_klines", "t", "t", root / "s", synthetic=True)
        self.assertTrue(r["dataset"].quality.ok, r["dataset"].quality.summary())


class TestIntradayFeatures(unittest.TestCase):
    def setUp(self):
        self.bars = make_asset(5, 1200, "2023-01-01", bar_hours=4.0)
        self.market = get_market("crypto4h")

    def test_intraday_features_are_added_and_are_causal(self):
        X, sig = fe.compute_features(self.bars, self.market)
        self.assertEqual(list(X.columns), fe.feature_names(4.0))
        for k in ("hod_sin", "hod_cos", "r120", "r240", "ma200"):
            self.assertIn(k, X.columns)
        pairs = {(round(a, 6), round(b, 6)) for a, b in zip(X["hod_sin"], X["hod_cos"])}
        self.assertEqual(len(pairs), 6)  # six heures d'ouverture (0, 4, 8, 12, 16, 20 h) : six couples (sinus, cosinus) distincts
        r = fe.causality_probe(self.bars, self.market, n_cuts=6)
        self.assertTrue(r["ok"], r)

    def test_warmup_is_longer_for_intraday_bars(self):
        X, sig = fe.compute_features(self.bars, self.market)
        ok = fe.valid_rows(X, sig)
        self.assertFalse(ok[:239].any())
        self.assertTrue(ok[300:].all())

    def test_daily_feature_set_is_unchanged(self):
        self.assertEqual(fe.feature_names(24.0), fe.FEATURES)
        X, _ = fe.compute_features(H.random_walk_bars(400, 3), get_market("crypto"))
        self.assertNotIn("hod_sin", X.columns)


class TestIntradayPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root, cls.store, cls.symbols = store_4h(n_assets=6, signal=0.0, seed=7)
        cls.panel = load_panel(cls.store, "crypto4h", LabelSpec(), min_bars=300)

    def test_dates_are_bar_timestamps_not_days(self):
        f = self.panel.frame
        self.assertEqual(self.panel.bars_per_day, 6.0)
        per_day = f.groupby(f["date"].dt.normalize())["date"].nunique().median()
        self.assertEqual(per_day, 6)  # six horodatages distincts par jour : la date n'est PAS arrondie au jour
        ids = np.unique(self.panel.arrays()["date_id"])
        self.assertGreater(len(ids), 2800)

    def test_splits_thresholds_are_in_bars_and_windows_are_disjoint(self):
        sp = make_splits(self.panel, final_bars=60 * 6, n_folds=3)
        self.assertIsNotNone(sp)
        a = self.panel.arrays()
        d = a["date_id"]
        self.assertEqual(sp.final_bars, 360)
        self.assertLess(d[sp.idx_fit].max() + sp.purge, d[sp.idx_cal].min())
        self.assertLess(d[sp.idx_cal].max() + sp.purge, d[sp.idx_final].min())

    def test_a_history_too_short_in_days_is_refused_even_with_many_bars(self):
        # 2000 barres de 4 h = 333 jours : moins de 400 jours communs → pas de découpage honnête
        root, store, syms = store_4h(n_assets=3, seed=8, min_bars=2000, max_bars=2100)
        p = load_panel(store, "crypto4h", LabelSpec(), min_bars=300)
        self.assertIsNone(make_splits(p, final_bars=360, n_folds=3))


class TestIntradaySession(unittest.TestCase):
    def test_null_world_is_conserved_and_signal_world_is_confirmed(self):
        root, store, syms = store_4h(n_assets=8, signal=0.0, seed=11)
        out, reg, led = H.run_session(store, root / "ws", syms[0], market="crypto4h", policy=ProtocolPolicy.fast(final_test_bars=100))
        try:
            self.assertEqual(out["status"], "INSUFFICIENT_EVIDENCE")
            self.assertIsNotNone(reg.champion("crypto4h_POOL_h1d1o"))
            self.assertIn("bougies de 4 h", out["explanation"])
            self.assertTrue(out["result"]["learning"]["learned"]["vol_learned"])
        finally:
            reg.close()
            led.close()
        root2, store2, syms2 = store_4h(n_assets=8, signal=0.6, seed=12)
        out2, reg2, led2 = H.run_session(store2, root2 / "ws", syms2[0], market="crypto4h", policy=ProtocolPolicy.fast(final_test_bars=100))
        try:
            self.assertEqual(out2["status"], "PROMOTE", out2["explanation"])
            self.assertEqual(out2["result"]["splits"]["final_bars_effective"], 600)  # 100 jours × 6 barres
        finally:
            reg2.close()
            led2.close()

    def test_daily_and_4h_models_live_side_by_side_in_one_workspace(self):
        ws = H.tmpdir() / "ws"
        sd, symd = H.make_store(H.tmpdir(), n_assets=8, signal=0.0, seed=21)
        o1, r1, l1 = H.run_session(sd, ws, symd[0], market="crypto")
        r1.close()
        l1.close()
        root, store, syms = store_4h(n_assets=6, signal=0.0, seed=22)
        o2, r2, l2 = H.run_session(store, ws, syms[0], market="crypto4h", policy=ProtocolPolicy.fast(final_test_bars=100))
        r2.close()
        l2.close()
        reg = ModelRegistry(ws / "registry", readonly=True)
        try:
            a, b = reg.champion("crypto_POOL_h1d1o"), reg.champion("crypto4h_POOL_h1d1o")
            self.assertIsNotNone(a)
            self.assertIsNotNone(b)
            self.assertNotEqual(a["version_id"], b["version_id"])
        finally:
            reg.close()

    def test_prediction_on_4h_bars_uses_the_4h_model_and_the_4h_horizon(self):
        root, store, syms = store_4h(n_assets=8, signal=0.0, seed=31)
        out, reg, led = H.run_session(store, root / "ws", syms[0], market="crypto4h", policy=ProtocolPolicy.fast(final_test_bars=100))
        reg.close()
        led.close()
        reg = ModelRegistry(root / "ws" / "registry", readonly=True)
        paper = PaperLedger(root / "paper.sqlite")
        try:
            ds = rebuild_dataset(store / "manifests" / f"{syms[1]}.json", store)
            key = model_key("crypto4h", syms[1], PredictionContract("crypto4h", syms[1]).label_spec())
            r = PredictionEngine(reg, paper).predict(ds, key)
            self.assertEqual(r["status"], "ok")
            self.assertEqual(r["market"], "crypto4h")
            import pandas as pd

            gap = pd.Timestamp(r["outcome_due_utc"]) - pd.Timestamp(r["asof"])
            self.assertEqual(gap, pd.Timedelta(hours=8))  # décision à la clôture, entrée à l'ouverture suivante, sortie 4 h plus tard : 2 barres
            self.assertFalse(r["model_confirmed"])
        finally:
            reg.close()
            paper.close()


if __name__ == "__main__":
    unittest.main()
