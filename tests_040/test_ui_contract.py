"""Contrat avec l'interface MMLab UI : le pont NON MODIFIÉ pilote le nouveau modèle, et les extracteurs de l'interface relisent ses rapports.

Ces tests sont ignorés si le dossier de l'interface (mmlab_ui/) n'est pas à côté du modèle.
"""
import importlib.util
import json
import subprocess
import sys
import unittest

import helpers040 as H
from mmlab.synthetic import make_universe  # noqa: F401
H.make_universe = make_universe

UI = H.ROOT / "mmlab_ui" / "mmlab_ui" / "mmlab_gui"
BRIDGE, EXTRACT = UI / "bridge" / "mmlab_bridge.py", UI / "core" / "extract.py"


def bridge(*args, timeout=900):
    p = subprocess.run([sys.executable, str(BRIDGE), *args, "--model-root", str(H.ROOT)], capture_output=True, text=True, timeout=timeout, encoding="utf-8",
                       env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8", "MMLAB_LEDGER_PACE": "0"})
    events = []
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    return p, events


@unittest.skipUnless(BRIDGE.exists() and EXTRACT.exists(), "dossier de l'interface absent")
class TestBridgeDrivesTheNewModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = H.tmpdir()
        files = H.make_universe(cls.root / "dl", 12, signal=0.0, seed=61, min_bars=600, max_bars=1000)
        cls.store, cls.ws = cls.root / "store", cls.root / "ws"
        cls.symbols = [s for s, _ in files]
        cls.files = dict(files)

    def result(self, events):
        res = [e for e in events if e.get("event") == "result"]
        self.assertTrue(res, f"aucun résultat ; événements : {events[-3:]}")
        return res[-1]["data"]

    def test_1_ping_reports_the_new_version(self):
        p, ev = bridge("ping")
        self.assertEqual(p.returncode, 0, p.stderr[-500:])
        data = self.result(ev)
        self.assertEqual(data["mmlab"], "0.4.0")
        self.assertIn("crypto", data["markets"])
        self.assertIn("fx", data["markets"])

    def test_2_import_train_predict_status_round_trip(self):
        for s in self.symbols:
            p, ev = bridge("import", "--store", str(self.store), "--symbol", s, "--market", "crypto", "--file", str(self.files[s]), "--format", "binance_klines",
                           "--source", "test", "--license", "aucune", "--synthetic")
            self.assertEqual(p.returncode, 0, p.stderr[-800:])
            self.assertIn(self.result(ev)["verdict"], ("UTILISABLE", "UTILISABLE_AVEC_RESERVES", "SYNTHETIQUE"))
        focus = self.symbols[0]
        p, ev = bridge("train", "--store", str(self.store), "--workspace", str(self.ws), "--symbol", focus, "--fast", "--final-bars", "300")
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])
        tr = self.result(ev)
        for k in ("status", "decision", "explanation", "reasons", "version_id", "reports", "n_bars", "seconds", "champion_before", "champion_after", "key"):
            self.assertIn(k, tr, k)
        self.assertEqual(tr["status"], "INSUFFICIENT_EVIDENCE")
        self.assertTrue(any(e.get("event") == "started" for e in ev))
        for name in ("training_html", "training_json", "validation_html", "validation_json"):
            self.assertTrue(__import__("pathlib").Path(tr["reports"][name]).exists(), name)
        # prédiction : un modèle appris mais non confirmé répond quand même (pour information), position à plat
        p, ev = bridge("predict", "--store", str(self.store), "--workspace", str(self.ws), "--symbol", focus)
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])
        pred = self.result(ev)
        self.assertEqual(pred["status"], "ok")
        self.assertFalse(pred["model_confirmed"])
        self.assertEqual(pred["decision_status"], "NO_CONFIRMED_EDGE")
        self.assertEqual(pred["simulated_exposure"], 0.0)
        self.assertTrue(0.0 < pred["p_up_calibrated"] < 1.0)
        self.assertTrue(pred["p_series"] and pred["bars30"] and pred["closes"])
        self.assertEqual(pred["last_study"]["status"], "INSUFFICIENT_EVIDENCE")
        # état
        p, ev = bridge("status", "--store", str(self.store), "--workspace", str(self.ws), "--symbol", focus)
        st = self.result(ev)
        self.assertIsNotNone(st["champion"])
        self.assertGreaterEqual(len(st["versions"]), 1)
        # les extracteurs de l'interface relisent les rapports du nouveau modèle
        spec = importlib.util.spec_from_file_location("ui_extract_t", EXTRACT)
        ex = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ex)
        sdir = __import__("pathlib").Path(tr["reports"]["validation_json"]).parent
        stats = ex.compact_stats(sdir)
        self.assertEqual(stats["status"], "INSUFFICIENT_EVIDENCE")
        charts = ex.study_charts(sdir)
        titles = " | ".join(c["title"] for c in charts)
        self.assertIn("Direction : perte", titles)
        self.assertIn("Volatilité : R²", titles)
        self.assertTrue(all(c["kind"] in ("line", "bars", "reliability") for c in charts))

    def test_3_not_enough_data_is_explained_by_the_bridge_not_a_crash(self):
        root = H.tmpdir()
        files = H.make_universe(root / "dl", 3, signal=0.0, seed=62, min_bars=200, max_bars=260)
        store, ws = root / "store", root / "ws"
        for s, f in files:
            p, ev = bridge("import", "--store", str(store), "--symbol", s, "--market", "crypto", "--file", str(f), "--format", "binance_klines", "--source", "test", "--license", "aucune", "--synthetic")
            self.assertEqual(p.returncode, 0, p.stderr[-800:])
        p, ev = bridge("train", "--store", str(store), "--workspace", str(ws), "--symbol", files[0][0], "--fast")
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])
        tr = self.result(ev)
        self.assertEqual(tr["status"], "NO_CHAMPION")
        self.assertIn("Pas assez de données", tr["explanation"])
        for name in ("training_html", "training_json", "validation_html", "validation_json"):
            self.assertTrue(__import__("pathlib").Path(tr["reports"][name]).exists(), name)
        p, ev = bridge("predict", "--store", str(store), "--workspace", str(ws), "--symbol", files[0][0])
        self.assertEqual(self.result(ev)["status"], "no_champion")  # l'interface affiche « aucune prédiction » : jamais une invention


if __name__ == "__main__":
    unittest.main()
