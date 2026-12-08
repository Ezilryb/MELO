"""Prédiction : lecture seule, un enregistrement par (marché, barre), position à plat sans confirmation, aucun regard vers l'avenir."""
import unittest

import helpers040 as H
import numpy as np
import pandas as pd

from mmlab.feature_engineering import model_key
from mmlab.labeling import LabelSpec, PredictionContract
from mmlab.model_registry import ModelRegistry
from mmlab.predict import PredictionEngine, score_frame
from mmlab.real_data import ingest, rebuild_dataset
from mmlab.registry import PaperLedger
from mmlab.synthetic import make_asset, write_klines

KEY = model_key("crypto", "X", LabelSpec())


class _World(unittest.TestCase):
    signal = 0.0
    seed = 51

    @classmethod
    def setUpClass(cls):
        cls.root = H.tmpdir()
        cls.store, cls.symbols = H.make_store(cls.root, n_assets=12, signal=cls.signal, seed=cls.seed)
        cls.ws = cls.root / "ws"
        cls.out, reg, led = H.run_session(cls.store, cls.ws, cls.symbols[0])
        reg.close()
        led.close()

    def setUp(self):
        self.reg = ModelRegistry(self.ws / "registry", readonly=True)
        self.paper = PaperLedger(self.root / f"paper_{self._testMethodName}.sqlite")
        self.engine = PredictionEngine(self.reg, self.paper)

    def tearDown(self):
        self.reg.close()
        self.paper.close()

    def ds(self, sym):
        return rebuild_dataset(self.store / "manifests" / f"{sym}.json", self.store)


class TestUnconfirmedModel(_World):
    def test_probability_is_given_for_information_and_the_position_is_flat(self):
        r = self.engine.predict(self.ds(self.symbols[1]), KEY)
        self.assertEqual(r["status"], "ok")
        self.assertFalse(r["model_confirmed"])
        self.assertTrue(r["position_forced_flat"])
        self.assertEqual(r["simulated_exposure"], 0.0)
        self.assertEqual(r["decision_status"], "NO_CONFIRMED_EDGE")
        self.assertTrue(0.3 < r["p_up_calibrated"] < 0.7)  # sans signal, la probabilité reste près de la fréquence de hausse
        self.assertLess(r["expected_return_interval"][0], 0.0)
        self.assertGreater(r["expected_return_interval"][1], 0.0)
        self.assertIn("warning", r)

    def test_one_record_per_market_and_bar(self):
        a, b = self.ds(self.symbols[1]), self.ds(self.symbols[2])
        ra, rb = self.engine.predict(a, KEY), self.engine.predict(b, KEY)
        self.assertEqual((ra["status"], rb["status"]), ("ok", "ok"))  # même date, deux marchés : deux enregistrements (clé de modèle commune)
        self.assertNotEqual(ra["hash"], rb["hash"])
        again = self.engine.predict(a, KEY)
        self.assertEqual(again["status"], "already_recorded")
        self.assertEqual(again["hash"], ra["hash"])
        fresh = PredictionEngine(self.reg, self.paper).predict(a, KEY)  # un autre moteur sur le même journal : toujours dédupliqué
        self.assertEqual(fresh["status"], "already_recorded")

    def test_a_market_the_model_never_saw_is_never_confirmed(self):
        f = write_klines(make_asset(321, 500, "2023-01-01"), self.root / "dl" / "NEWCOIN_1d.csv")
        ingest(f, "NEWCOINUSDT", "crypto", "binance_klines", "test", "aucune", self.store, synthetic=True)
        r = self.engine.predict(self.ds("NEWCOINUSDT"), KEY)
        self.assertEqual(r["status"], "ok")
        self.assertFalse(r["universe_member"])
        self.assertFalse(r["model_confirmed"])
        self.assertIn("n'a pas participé", r["warning"])


class TestConfirmedModel(_World):
    signal = 0.6
    seed = 52

    def test_a_confirmed_model_takes_a_simulated_position_with_costs_and_risk(self):
        taken = []
        for s in self.symbols[:8]:
            r = self.engine.predict(self.ds(s), KEY)
            self.assertTrue(r["model_confirmed"])
            self.assertIn(r["decision_status"], ("SIMULATED_LONG", "SIMULATED_SHORT", "SIMULATED_LONG_RISK_CAPPED", "SIMULATED_SHORT_RISK_CAPPED", "FLAT_NO_EDGE_AFTER_COSTS"))
            if r["decision_status"].startswith("SIMULATED"):
                taken.append(r)
                self.assertGreater(r["simulated_exposure"], 0.0)
                self.assertLessEqual(r["simulated_exposure"], 1.0)
                self.assertGreater(r["estimated_cost"], 0.0)
                self.assertEqual(np.sign(r["position"]), np.sign(r["expected_return"]))
        self.assertGreater(len(taken), 0)


class TestNoLookAhead(_World):
    signal = 0.4
    seed = 53

    def test_scoring_truncated_history_gives_exactly_the_same_probability(self):
        art = self.reg.load(self.reg.champion(KEY)["version_id"])
        ds = self.ds(self.symbols[0])
        full = score_frame(art, ds.bars, ds.market)
        rng = np.random.default_rng(3)
        for cut in rng.integers(250, len(ds.bars) - 5, 6):
            part = score_frame(art, ds.bars.iloc[: cut + 1], ds.market)
            for col in ("p_up_calibrated", "expected_return", "q05", "q95"):
                np.testing.assert_allclose(part[col].iloc[-1], full[col].iloc[cut], rtol=1e-9, atol=1e-12, err_msg=f"{col}@{cut}")

    def test_short_history_gives_insufficient_history_not_a_guess(self):
        ds = self.ds(self.symbols[0])
        early = ds.bars.index[60]
        r = self.engine.predict(ds, KEY, asof=early, record=False)
        self.assertEqual(r["status"], "insufficient_history")

    def test_registry_must_be_readonly_for_predictions(self):
        rw = ModelRegistry(self.ws / "registry")
        try:
            with self.assertRaises(ValueError):
                PredictionEngine(rw, self.paper)
        finally:
            rw.close()

    def test_no_model_no_prediction(self):
        r = self.engine.predict(self.ds(self.symbols[0]), "crypto_POOL_h9d1o")
        self.assertEqual(r["status"], "no_champion")

    def test_every_returned_value_is_json_serialisable(self):
        import json

        from mmlab.registry import to_jsonable

        r = self.engine.predict(self.ds(self.symbols[4]), KEY, record=False)
        json.dumps(to_jsonable(r))


if __name__ == "__main__":
    unittest.main()
