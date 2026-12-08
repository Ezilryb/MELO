"""Rapports (contrat JSON lu par l'interface, absence de valeurs brutes) et audit des données (un marché court peut participer, un marché minuscule non)."""
import json
import re
import unittest

import helpers040 as H
import pandas as pd

from mmlab.real_data import audit_dataset, ingest, rebuild_dataset
from mmlab.reports import learning_charts, training_report, validation_report
from mmlab.synthetic import make_asset, write_klines


class TestReports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = H.tmpdir()
        cls.store, cls.symbols = H.make_store(cls.root, n_assets=12, signal=0.0, seed=71)
        cls.out, reg, led = H.run_session(cls.store, cls.root / "ws", cls.symbols[0])
        reg.close()
        led.close()
        cls.sdir = cls.root / "ws" / "studies" / cls.symbols[0]
        cls.tp, cls.tj = training_report(cls.out["result"], cls.sdir)
        cls.vp, cls.vj = validation_report(cls.out["result"], cls.sdir)

    def test_files_and_json_contract_used_by_the_interface(self):
        for p in (self.tp, self.tj, self.vp, self.vj):
            self.assertTrue(p.exists() and p.stat().st_size > 500, p)
        v = json.loads(self.vj.read_text(encoding="utf-8"))
        for k in ("status", "explanation", "final_test_opened", "criteria"):
            self.assertIn(k, v)
        t = json.loads(self.tj.read_text(encoding="utf-8"))
        dev = t["development"]
        self.assertIn("chosen", dev["selection"])
        self.assertTrue(dev["candidates"] and all("auc" in c for c in dev["candidates"].values()))
        self.assertIn("final", dev["ensemble_weights"])

    def test_learning_charts_are_always_present(self):
        charts = learning_charts(self.out["result"])
        self.assertGreaterEqual(len(charts), 4)
        html = self.vp.read_text(encoding="utf-8")
        for title in ("Direction : perte", "Direction : compétence hors échantillon", "Volatilité : R² au fil des rounds", "plis glissants successifs"):
            self.assertIn(title, html)

    def test_report_says_what_is_not_established_and_never_prints_raw_values(self):
        for p in (self.tp, self.vp):
            html = p.read_text(encoding="utf-8")
            self.assertIn("biais du survivant", html)
            text = re.sub(r"<svg.*?</svg>|<style.*?</style>", " ", html, flags=re.S)
            text = re.sub(r"<[^>]+>", " ", text)
            for bad in (" nan ", " None ", "array(", "np.float", " inf "):
                self.assertNotIn(bad, text, f"{p.name} contient {bad!r}")
        html = self.vp.read_text(encoding="utf-8")
        self.assertIn("non confirmé", html)
        # soit le criblage a fermé la fenêtre finale (elle reste intacte), soit elle a été ouverte et les critères échoués sont listés : jamais un silence
        self.assertTrue("intacte" in html or "critères préétablis" in html)

    def test_json_is_strict_json(self):
        for p in (self.vj, self.tj):
            json.loads(p.read_text(encoding="utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"constante non JSON : {c}")))


class TestReportsWhenNothingCouldBeTrained(unittest.TestCase):
    def test_not_enough_data_gives_an_explanatory_report_not_a_crash(self):
        root = H.tmpdir()
        store, symbols = H.make_store(root, n_assets=3, signal=0.0, seed=95, min_bars=200, max_bars=260)
        out, reg, led = H.run_session(store, root / "ws", symbols[0])
        reg.close()
        led.close()
        self.assertEqual(out["status"], "NO_CHAMPION")
        sdir = root / "ws" / "studies" / symbols[0]
        tp, tj = training_report(out["result"], sdir)
        vp, vj = validation_report(out["result"], sdir)
        for p in (tp, tj, vp, vj):
            self.assertTrue(p.exists() and p.stat().st_size > 100, p)
        html = vp.read_text(encoding="utf-8")
        self.assertIn("Pas assez de données", html)
        self.assertIn("Que faire", html)
        v = json.loads(vj.read_text(encoding="utf-8"))
        self.assertEqual(v["status"], "NO_CHAMPION")
        self.assertEqual(v["criteria"], [])
        self.assertFalse(v["final_test_opened"])


class TestAuditForTheCommonModel(unittest.TestCase):
    def _audit(self, n_bars):
        root = H.tmpdir()
        f = write_klines(make_asset(5, n_bars, "2022-01-01"), root / "X_1d.csv")
        res = ingest(f, "XUSDT", "crypto", "binance_klines", "test", "aucune", root / "store", synthetic=False)
        return audit_dataset(res["dataset"], res["manifest"])

    def test_a_young_market_can_join_the_common_model(self):
        a = self._audit(420)
        self.assertEqual(a["blocking"], [])
        self.assertTrue(a["sufficiency"]["protocol_feasible"])

    def test_a_tiny_history_is_blocking_and_explains_why(self):
        a = self._audit(140)
        self.assertTrue(any("minimum pour participer au modèle commun" in b for b in a["blocking"]))
        self.assertEqual(a["verdict"], "NON_UTILISABLE")

    def test_a_short_market_gets_a_reserve_not_a_refusal(self):
        a = self._audit(250)
        self.assertEqual(a["blocking"], [])
        self.assertTrue(any("pèsera peu" in r for r in a["reserves"]))


if __name__ == "__main__":
    unittest.main()
