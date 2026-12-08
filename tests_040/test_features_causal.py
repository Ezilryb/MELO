"""Anti-fuite : aucune variable ne voit le futur ; les cibles sont exactement celles du contrat."""
import unittest

import helpers040 as H  # noqa: F401 (chemin + environnement)
import numpy as np

from mmlab import feature_engineering as fe
from mmlab.labeling import LabelSpec, PredictionContract
from mmlab.markets import get_market


class TestCausality(unittest.TestCase):
    def setUp(self):
        self.bars = H.random_walk_bars(400, seed=1)
        self.market = get_market("crypto")

    def test_probe_passes_on_the_real_features(self):
        r = fe.causality_probe(self.bars, self.market, n_cuts=8)
        self.assertTrue(r["ok"], r)
        self.assertGreaterEqual(r["n_cuts"], 5)

    def test_changing_the_future_never_changes_the_past(self):
        X1, s1 = fe.compute_features(self.bars, self.market)
        b2 = self.bars.copy()
        b2.iloc[250:, b2.columns.get_loc("close")] *= 1.7  # on bouleverse tout ce qui suit la barre 250
        b2.iloc[250:, b2.columns.get_loc("high")] *= 1.7
        X2, s2 = fe.compute_features(b2, self.market)
        np.testing.assert_allclose(X1.iloc[:250].to_numpy(float), X2.iloc[:250].to_numpy(float), equal_nan=True, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s1.iloc[:250].to_numpy(float), s2.iloc[:250].to_numpy(float), equal_nan=True)

    def test_probe_detects_a_deliberately_leaky_feature(self):
        orig = fe.compute_features

        def leaky(bars, market):
            X, sig = orig(bars, market)
            X = X.copy()
            X["r1"] = np.log(bars["close"].shift(-1) / bars["close"]) / sig  # TRICHE : rendement de demain
            return X, sig

        fe.compute_features = leaky
        try:
            r = fe.causality_probe(self.bars, self.market, n_cuts=6)
        finally:
            fe.compute_features = orig
        self.assertFalse(r["ok"])
        self.assertIn("r1", r["bad_features"])

    def test_no_feature_identifies_the_asset_or_the_price_level(self):
        for banned in ("symbol", "close", "open", "high", "low", "price", "date"):
            self.assertNotIn(banned, fe.FEATURES)

    def test_volume_missing_is_tolerated(self):
        b = self.bars.copy()
        b["volume"] = np.nan
        X, sig = fe.compute_features(b, self.market)
        self.assertTrue(X[fe.VOLUME_FEATURES].isna().all().all())
        ok = fe.valid_rows(X, sig)
        self.assertGreater(ok.sum(), 200)  # le volume manquant ne détruit pas les lignes


class TestTargets(unittest.TestCase):
    def test_label_is_open_to_open_after_the_execution_delay(self):
        bars = H.random_walk_bars(300, seed=2)
        _, sig = fe.compute_features(bars, get_market("crypto"))
        for h, d in ((1, 1), (3, 1), (1, 2)):
            tg = fe.compute_targets(bars, LabelSpec(horizon=h, delay_bars=d), sig)
            o = bars["open"].to_numpy()
            t = 150
            self.assertAlmostEqual(float(tg["fwd_ret"].iloc[t]), float(np.log(o[t + d + h] / o[t + d])), places=12)
            self.assertTrue(np.isnan(tg["fwd_ret"].iloc[-(d + h):]).all())  # les dernières barres n'ont pas d'étiquette

    def test_contract_forbids_executing_at_the_observed_price(self):
        with self.assertRaises(ValueError):
            LabelSpec(horizon=1, delay_bars=0)
        with self.assertRaises(ValueError):
            PredictionContract("crypto", "X", horizon=0)

    def test_model_key_is_shared_by_all_assets_of_a_market(self):
        ls = LabelSpec()
        self.assertEqual(fe.model_key("crypto", "BTCUSDT", ls), fe.model_key("crypto", "ETHUSDT", ls))
        self.assertNotEqual(fe.model_key("crypto", "BTCUSDT", ls), fe.model_key("fx", "BTCUSDT", ls))
        self.assertNotEqual(fe.model_key("crypto", "X", ls), fe.model_key("crypto", "X", LabelSpec(horizon=3)))


if __name__ == "__main__":
    unittest.main()
