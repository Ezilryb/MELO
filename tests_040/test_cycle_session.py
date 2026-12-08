"""Séances complètes : le modèle apprend et reste toujours ; le protocole décide seulement s'il est CONFIRMÉ."""
import json
import unittest

import helpers040 as H
import numpy as np

from mmlab.feature_engineering import model_key
from mmlab.labeling import LabelSpec
from mmlab.protocol import ProtocolPolicy
from mmlab.real_data import ingest
from mmlab.synthetic import make_asset, write_klines

KEY = model_key("crypto", "X", LabelSpec())


class TestNullWorld(unittest.TestCase):
    """Contrôle NÉGATIF : aucun avantage de direction. Le modèle apprend la volatilité, ne prétend rien d'autre, et est conservé."""

    @classmethod
    def setUpClass(cls):
        cls.root = H.tmpdir()
        cls.store, cls.symbols = H.make_store(cls.root, n_assets=14, signal=0.0, seed=21)
        cls.ws = cls.root / "ws"
        cls.out, reg, led = H.run_session(cls.store, cls.ws, cls.symbols[0])
        cls.res = cls.out["result"]
        cls.champion = reg.champion(KEY)
        cls.trials = led.trials()
        cls.pool_openings = led.openings("POOL:crypto")
        reg.close()
        led.close()

    def test_nothing_is_confirmed_but_nothing_is_thrown_away(self):
        self.assertEqual(self.out["status"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(self.out["decision"], "working_model")
        self.assertIsNotNone(self.champion)  # LE MODÈLE EXISTE : c'est le cœur de la refonte
        self.assertFalse(self.champion["confirmed"])
        self.assertIn("conservé", self.out["explanation"])

    def test_the_locked_final_window_stays_closed_and_intact(self):
        self.assertFalse(self.res["final_test_opened"])
        self.assertEqual(self.pool_openings, [])
        sealed = [t for t in self.trials if t["stage"] == "final_test"]
        self.assertEqual(len(sealed), 1)
        self.assertEqual(sealed[0]["status"], "abandoned")
        self.assertIn("intacte", sealed[0]["reason"])

    def test_the_learning_curve_is_in_the_ledger_for_the_live_view(self):
        inner = [t for t in self.trials if t["stage"] == "inner_cv"]
        with_auc = [t for t in inner if "auc" in t["metrics"]]
        self.assertGreaterEqual(len(with_auc), 4)  # la courbe dessinée par l'interface (une AUC par palier)
        self.assertTrue(any(t["name"].startswith("vol") for t in inner))
        self.assertGreaterEqual(len([t for t in self.trials if t["stage"] == "outer_wf"]), 6)
        self.assertEqual(len([t for t in self.trials if t["stage"] == "candidate"]), 3)
        stages_in_order = [t["stage"] for t in self.trials]
        self.assertEqual(stages_in_order, sorted(stages_in_order, key=["inner_cv", "outer_wf", "candidate", "final_test"].index))

    def test_what_was_learned_is_reported_honestly(self):
        lr = self.res["learning"]["learned"]
        self.assertTrue(lr["vol_learned"])
        self.assertGreater(lr["vol_r2_best"], lr["vol_persistence_r2"])
        self.assertFalse(lr["direction_learned"])
        self.assertAlmostEqual(lr["direction_oos_auc"], 0.5, delta=0.04)
        self.assertEqual(self.res["development"]["screening"]["passed"], False)

    def test_every_session_artifact_is_written(self):
        sess = list((self.ws / "sessions").glob("*.json"))
        self.assertGreaterEqual(len(sess), 2)  # la séance et l'historique d'apprentissage
        hist = json.loads(next(p for p in sess if p.name.endswith("__history.json")).read_text(encoding="utf-8"))
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["n_assets"], 14)

    def test_identical_second_session_is_reused_without_new_looks_or_trials(self):
        n_before = len(self.trials)
        out2, reg, led = H.run_session(self.store, self.ws, self.symbols[3])  # autre marché mis en avant, mêmes données, même protocole
        try:
            self.assertTrue(out2["result"]["reused"])
            self.assertEqual(out2["result"]["focus"], self.symbols[3])
            self.assertEqual(out2["version_id"], self.out["version_id"])
            self.assertEqual(len(led.trials()), n_before)
            self.assertIn("déjà réalisée", out2["explanation"])
        finally:
            reg.close()
            led.close()


class TestLearningAccumulatesAcrossSessions(unittest.TestCase):
    """Chaque marché ajouté fait grandir le panel : nouvelle séance, nouvelle version, historique d'apprentissage."""

    def test_adding_a_market_triggers_a_new_session_and_extends_the_history(self):
        root = H.tmpdir()
        store, symbols = H.make_store(root, n_assets=12, signal=0.0, seed=31)
        ws = root / "ws"
        out1, reg, led = H.run_session(store, ws, symbols[0])
        reg.close()
        led.close()
        extra = write_klines(make_asset(999, 900, "2021-06-01", market_returns=None), root / "dl" / "EXTRAUSDT_1d.csv")
        ingest(extra, "EXTRAUSDT", "crypto", "binance_klines", "test", "aucune", store, synthetic=True)
        out2, reg, led = H.run_session(store, ws, symbols[0])
        try:
            self.assertFalse(out2["result"]["reused"])
            self.assertEqual(out2["result"]["panel"]["n_assets"], 13)
            self.assertNotEqual(out2["version_id"], out1["version_id"])
            self.assertEqual(reg.champion(KEY)["version_id"], out2["version_id"])  # le modèle le plus récent est le modèle courant
            hist = json.loads((ws / "sessions" / f"{KEY}__history.json").read_text(encoding="utf-8"))
            self.assertEqual([h["n_assets"] for h in hist], [12, 13])
            self.assertEqual(len([t for t in led.trials() if t["stage"] == "candidate"]), 6)  # les essais S'ADDITIONNENT : le multiple testing est compté
        finally:
            reg.close()
            led.close()


class TestSignalWorld(unittest.TestCase):
    """Contrôle POSITIF : un vrai avantage planté doit être retrouvé, confirmé, puis ne pas être remplacé à la légère."""

    @classmethod
    def setUpClass(cls):
        cls.root = H.tmpdir()
        cls.store, cls.symbols = H.make_store(cls.root, n_assets=14, signal=0.6, seed=22)
        cls.ws = cls.root / "ws"
        cls.out, reg, led = H.run_session(cls.store, cls.ws, cls.symbols[0])
        cls.res = cls.out["result"]
        cls.champion = reg.champion(KEY)
        cls.openings = led.openings("POOL:crypto")
        cls.focus_openings = led.openings(cls.symbols[0])
        reg.close()
        led.close()

    def test_promoted_with_the_twelve_criteria(self):
        self.assertEqual(self.out["status"], "PROMOTE")
        self.assertEqual(len(self.res["criteria"]), 12)
        self.assertTrue(all(c["passed"] for c in self.res["criteria"]), [c["id"] for c in self.res["criteria"] if not c["passed"]])
        self.assertTrue(self.champion["confirmed"])
        self.assertGreater(self.res["final"]["discrimination"]["ci_low"], 0.5)

    def test_the_final_window_is_opened_exactly_once_and_logged(self):
        self.assertEqual(len(self.openings), 1)
        self.assertEqual(len(self.focus_openings), 1)
        self.assertEqual(self.openings[0]["n_overlap"], 0)

    def test_a_confirmed_champion_is_kept_when_a_new_session_does_not_prove_better(self):
        # même données mais protocole différent (autre nombre de rééchantillonnages) : nouvelle séance, mêmes preuves, pas de victoire démontrée
        out2, reg, led = H.run_session(self.store, self.ws, self.symbols[0], policy=ProtocolPolicy.fast(final_test_bars=300, n_boot=250))
        try:
            self.assertEqual(out2["status"], "KEEP_CHAMPION")
            self.assertEqual(reg.champion(KEY)["version_id"], self.out["version_id"])
            self.assertTrue(reg.champion(KEY)["confirmed"])
            self.assertEqual(out2["result"]["n_looks"], 1)  # la deuxième consultation chevauche la première : elle est comptée
            self.assertEqual(len(led.openings("POOL:crypto")), 2)
        finally:
            reg.close()
            led.close()


class TestSmallAndOddInputs(unittest.TestCase):
    def test_a_single_market_trains_but_cannot_be_confirmed_as_a_common_model(self):
        root = H.tmpdir()
        store, symbols = H.make_store(root, n_assets=1, signal=0.6, seed=41, min_bars=3000, max_bars=3100)
        out, reg, led = H.run_session(store, root / "ws", symbols[0])
        try:
            self.assertEqual(out["status"], "INSUFFICIENT_EVIDENCE")
            self.assertIsNotNone(reg.champion(KEY))
            self.assertIn("data_sufficient", [c["id"] for c in out["result"]["criteria"] if not c["passed"]])
        finally:
            reg.close()
            led.close()

    def test_too_little_history_yields_no_model_and_says_why(self):
        root = H.tmpdir()
        store, symbols = H.make_store(root, n_assets=3, signal=0.0, seed=42, min_bars=200, max_bars=260)
        out, reg, led = H.run_session(store, root / "ws", symbols[0])
        try:
            self.assertEqual(out["status"], "NO_CHAMPION")
            self.assertEqual(out["decision"], "no_model")
            self.assertIsNone(reg.champion(KEY))
            self.assertIn("Pas assez de données", out["explanation"])
        finally:
            reg.close()
            led.close()

    def test_forex_market_runs_with_its_own_calendar_and_costs(self):
        root = H.tmpdir()
        store, symbols = H.make_store(root, n_assets=8, signal=0.5, seed=43, market="fx")
        out, reg, led = H.run_session(store, root / "ws", symbols[0], market="fx")
        try:
            self.assertIn(out["status"], ("PROMOTE", "INSUFFICIENT_EVIDENCE"))
            self.assertIsNotNone(reg.champion(model_key("fx", "X", LabelSpec())))
            self.assertEqual(out["result"]["market"], "fx")
        finally:
            reg.close()
            led.close()

    def test_a_focus_market_that_cannot_join_the_pool_is_reported_not_silently_ignored(self):
        root = H.tmpdir()
        store, symbols = H.make_store(root, n_assets=6, signal=0.0, seed=44)
        short = write_klines(make_asset(7, 120, "2024-01-01"), root / "dl" / "SHORTUSDT_1d.csv")
        ingest(short, "SHORTUSDT", "crypto", "binance_klines", "test", "aucune", store, synthetic=True)
        with self.assertRaises(ValueError) as cm:
            H.run_session(store, root / "ws", "SHORTUSDT")
        self.assertIn("SHORTUSDT", str(cm.exception))
        self.assertIn("minimum", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
