"""Tests du cœur (sans Qt, sans réseau). Lancer :  python -m unittest discover -s tests -v

Les tests d'intégration utilisent le VRAI modèle MMLab et ses données synthétiques ; ils sont ignorés si le dossier du modèle est introuvable.
Aucun appel réseau : Binance et Mistral sont remplacés par des doublures.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["MMLAB_UI_HOME"] = tempfile.mkdtemp(prefix="mmlabui_")

from mmlab_gui import paths  # noqa: E402
from mmlab_gui.config import Settings  # noqa: E402
from mmlab_gui.core import binance, extract, mistral, pythons  # noqa: E402
from mmlab_gui.core.runner import BridgeError, BridgeRunner, DependencyError, python_executable  # noqa: E402
from mmlab_gui.core.assets import extract_asset, safe_symbol  # noqa: E402
from mmlab_gui.core.pipeline import Pipeline, UserError, detect_format, ledger_progress  # noqa: E402
from mmlab_gui.core.profiles import ProfileBook  # noqa: E402
from mmlab_gui.core.store import ChatStore  # noqa: E402
from mmlab_gui.core.verdict import build_verdict, fr_pct  # noqa: E402
from mmlab_gui.core.welcome import pick_phrase  # noqa: E402

MODEL_ROOT = paths.find_model_root(Path(os.environ["MMLAB_MODEL_ROOT"]) if os.environ.get("MMLAB_MODEL_ROOT") else None)
FIXTURE = (glob.glob(str(MODEL_ROOT / "exemple_sortie_030" / "donnees" / "raw" / "FIXTURE_SIGNAL" / "*.csv")) or [None])[0] if MODEL_ROOT else None
DAY = 86_400_000


class TestAssets(unittest.TestCase):
    def test_names_and_pairs(self):
        cases = {"Bitcoin": "BTCUSDT", "prédis Bitcoin demain": "BTCUSDT", "ETH/USDT": "ETHUSDT", "solana": "SOLUSDT", "btcusdt": "BTCUSDT",
                 "BTC-EUR": "BTCEUR", "Est-ce que le Bitcoin va monter ?": "BTCUSDT", "bitcoin cash": "BCHUSDT"}
        for text, sym in cases.items():
            self.assertEqual(extract_asset(text).symbol, sym, text)

    def test_nothing_recognised(self):
        self.assertIsNone(extract_asset(""))
        self.assertIsNone(extract_asset("quel temps fait-il"))

    def test_ambiguous_ticker_needs_capitals(self):
        self.assertTrue(extract_asset("prédis SOL").symbol == "SOLUSDT" and not extract_asset("SOL").guessed)
        self.assertTrue(extract_asset("sol").guessed)  # minuscules : à valider en ligne

    def test_safe_symbol(self):
        self.assertEqual(safe_symbol("cac 40"), "CAC_40")
        self.assertEqual(safe_symbol("  "), "DATA")


def make_klines(n: int, start_ms: int = 1_546_300_800_000, price: float = 100.0) -> list[list]:
    rows, p = [], price
    for i in range(n):
        t = start_ms + i * DAY
        p *= 1.0 + 0.01 * ((i * 7919) % 11 - 5) / 5.0
        rows.append([t, f"{p:.4f}", f"{p * 1.01:.4f}", f"{p * 0.99:.4f}", f"{p * 1.002:.4f}", "1000.0", t + DAY - 1, "0", 1, "0", "0", "0"])
    return rows


def fake_fetch_factory(rows: list[list]):
    calls = []

    def fetch(symbol, start_ms=0, interval="1d", limit=1000, **_):
        calls.append(start_ms)
        if symbol == "NOPEUSDT":
            raise binance.UnknownSymbol("Binance ne connaît pas le symbole « NOPEUSDT ».")
        return [r for r in rows if r[0] >= start_ms][:limit]

    fetch.calls = calls
    return fetch


class TestBinance(unittest.TestCase):
    def test_pagination_dedup_and_incomplete_candle(self):
        rows = make_klines(2500)
        now_ms = rows[-1][0] + DAY // 2  # la dernière bougie n'est pas terminée
        fetch = fake_fetch_factory(rows)
        with tempfile.TemporaryDirectory() as d:
            dl = binance.download_daily("BTCUSDT", Path(d), now_ms=now_ms, fetch=fetch)
            self.assertEqual(dl.n_rows, 2499)
            self.assertEqual(dl.dropped_incomplete, 1)
            lines = dl.path.read_text().splitlines()
            self.assertEqual(len(lines), 2499)
            self.assertTrue(lines[0].split(",")[0].isdigit())  # pas d'en-tête : format klines
            self.assertEqual(len(lines[0].split(",")), 12)
            self.assertGreaterEqual(len(fetch.calls), 3)  # 2500 bougies = 3 pages de 1000
            again = binance.download_daily("BTCUSDT", Path(d), now_ms=now_ms, fetch=fetch)
            self.assertTrue(again.reused)

    def test_unknown_symbol_propagates(self):
        with self.assertRaises(binance.UnknownSymbol):
            binance.download_daily("NOPEUSDT", Path(tempfile.mkdtemp()), fetch=fake_fetch_factory([]))

    def test_http_400_invalid_symbol(self):
        def http_get(url, timeout=20):
            raise urllib.error.HTTPError(url, 400, "bad", {}, __import__("io").BytesIO(b'{"code":-1121,"msg":"Invalid symbol."}'))
        with self.assertRaises(binance.UnknownSymbol):
            binance.fetch_klines("XXXUSDT", http_get=http_get)

    def test_falls_back_to_second_server(self):
        seen = []

        def http_get(url, timeout=20):
            seen.append(url)
            if url.startswith("https://api.binance.com"):
                raise urllib.error.HTTPError(url, 451, "unavailable", {}, __import__("io").BytesIO(b""))
            return json.dumps(make_klines(2)).encode()
        out = binance.fetch_klines("BTCUSDT", http_get=http_get)
        self.assertEqual(len(out), 2)
        self.assertTrue(seen[-1].startswith("https://data-api.binance.vision"))


class TestVerdictAndMistral(unittest.TestCase):
    PRED = {"status": "ok", "p_up_calibrated": 0.7187, "expected_return": 0.0184, "expected_return_interval": [-0.0323, 0.0784], "decision_status": "SIMULATED_LONG",
            "asof_utc": "2026-11-20T00:00:00+00:00", "horizon": 1, "model_confirmed": True, "simulated_exposure": 0.147, "estimated_cost": 0.0008,
            "last_study": {"status": "PROMOTE"}}
    NOW = datetime(2026, 11, 21, tzinfo=timezone.utc)

    def test_phrase_contains_facts(self):
        v = build_verdict(self.PRED, "BTCUSDT", "Crypto", now=self.NOW)
        self.assertEqual(v.direction, "up")
        self.assertIn("71,9 %", v.phrase)
        for f in v.facts:
            self.assertIn(f, v.phrase)
        self.assertEqual(v.warnings, [])

    def test_flat_when_no_edge_and_stale_warning(self):
        p = {**self.PRED, "decision_status": "FLAT_NO_EDGE_AFTER_COSTS", "asof_utc": "2026-11-01T00:00:00+00:00"}
        v = build_verdict(p, "BTCUSDT", "Crypto", now=self.NOW)
        self.assertEqual(v.direction, "flat")
        self.assertTrue(any("ne sont pas à jour" in w for w in v.warnings))

    def test_no_champion(self):
        v = build_verdict({"status": "no_champion", "last_study": {"status": "INSUFFICIENT_EVIDENCE"}}, "BTCUSDT", "Crypto")
        self.assertEqual(v.kind, "no_champion")
        self.assertIn("aucune prédiction", v.phrase)

    def test_mistral_conforming_phrase_is_used(self):
        v = build_verdict(self.PRED, "BTCUSDT", "Crypto", now=self.NOW)
        post = lambda url, headers, body: {"choices": [{"message": {"content": json.dumps({"phrase": v.phrase, "erreur": False, "details": []})}}]}  # noqa: E731
        r = mistral.review(v, "key", "m", post=post)
        self.assertTrue(r.ok)
        self.assertEqual(r.phrase, v.phrase)

    def test_mistral_altered_numbers_are_rejected(self):
        v = build_verdict(self.PRED, "BTCUSDT", "Crypto", now=self.NOW)
        bad = v.phrase.replace("71,9 %", "82,0 %")
        post = lambda url, headers, body: {"choices": [{"message": {"content": json.dumps({"phrase": bad, "erreur": False, "details": []})}}]}  # noqa: E731
        r = mistral.review(v, "key", "m", post=post)
        self.assertFalse(r.ok)
        self.assertEqual(r.phrase, v.phrase)  # la phrase locale reste affichée
        self.assertIn("valeurs exactes", r.note)

    def test_mistral_failures_never_raise(self):
        v = build_verdict(self.PRED, "BTCUSDT", "Crypto", now=self.NOW)
        def http401(url, headers, body): raise urllib.error.HTTPError(url, 401, "x", {}, None)
        self.assertIn("clé API refusée", mistral.review(v, "k", "m", post=http401).note)
        def net(url, headers, body): raise urllib.error.URLError("pas de réseau")
        self.assertIn("injoignable", mistral.review(v, "k", "m", post=net).note)
        def junk(url, headers, body): return {"choices": [{"message": {"content": "pas du json"}}]}
        self.assertIn("illisible", mistral.review(v, "k", "m", post=junk).note)
        self.assertIn("absente", mistral.review(v, "", "m").note)

    def test_request_is_deterministic_json(self):
        v = build_verdict(self.PRED, "BTCUSDT", "Crypto", now=self.NOW)
        captured = {}
        def post(url, headers, body):
            captured.update(body)
            return {"choices": [{"message": {"content": json.dumps({"phrase": v.phrase, "erreur": False})}}]}
        mistral.review(v, "k", "mistral-small-latest", post=post)
        self.assertEqual(captured["temperature"], 0)
        self.assertEqual(captured["response_format"], {"type": "json_object"})

    def test_fr_pct(self):
        self.assertEqual(fr_pct(0.5734), "57,3 %")


@unittest.skipUnless(MODEL_ROOT, "dossier du modèle introuvable")
class TestModelRootDetection(unittest.TestCase):
    def test_accepts_root_package_parent_and_rejects_others(self):
        self.assertEqual(paths.normalize_model_root(MODEL_ROOT), MODEL_ROOT)
        self.assertEqual(paths.normalize_model_root(MODEL_ROOT / "mmlab"), MODEL_ROOT)  # on a désigné le paquet lui-même
        self.assertIsNotNone(paths.normalize_model_root(MODEL_ROOT.parent))  # un dossier qui contient le modèle
        self.assertIsNone(paths.normalize_model_root(Path(tempfile.mkdtemp())))
        self.assertEqual(Settings(model_root=str(MODEL_ROOT / "mmlab")).resolved_model_root(), MODEL_ROOT)


class TestPythonDetection(unittest.TestCase):
    def test_parse_py_launcher_output(self):
        out = " -V:3.12 *        C:\\Users\\a b\\AppData\\Local\\Programs\\Python\\Python312\\python.exe\n -V:3.14          C:\\Python314\\python.exe\n"
        self.assertEqual(len(pythons.parse_py_launcher(out)), 2)

    def test_probe_current_python_has_everything(self):
        info = pythons.probe(sys.executable)
        self.assertTrue(info["ok"], info)
        self.assertEqual(info["missing"], [])

    @unittest.skipIf(os.name == "nt", "script shell")
    def test_probe_reports_missing_scikit_learn(self):
        fake = Path(tempfile.mkdtemp()) / "python"
        fake.write_text('#!/bin/sh\necho \'{"version": "3.9.0", "missing": ["sklearn"]}\'\n')
        fake.chmod(0o755)
        info = pythons.probe(str(fake))
        self.assertFalse(info["ok"])
        self.assertEqual(info["missing"], ["sklearn"])
        self.assertFalse(pythons.probe("/nonexistent/python")["ok"])

    def test_detect_skips_excluded_and_finds_a_working_python(self):
        found = pythons.detect(MODEL_ROOT)
        self.assertTrue(found and found["ok"])
        self.assertIsNone(pythons.detect(MODEL_ROOT, exclude=set(pythons.candidates(MODEL_ROOT))))

    @unittest.skipUnless(MODEL_ROOT, "dossier du modèle introuvable")
    def test_install_plan_prefers_tested_versions_on_python_312(self):
        cmd, label = pythons.install_plan("python", "3.12.3", MODEL_ROOT)
        self.assertIn("requirements-lock.txt", " ".join(cmd))
        cmd2, _ = pythons.install_plan("python", "3.14.0", MODEL_ROOT)
        self.assertIn("requirements.txt", " ".join(cmd2))
        self.assertNotIn("lock", " ".join(cmd2))

    def test_missing_library_gives_an_actionable_error(self):
        root = Path(tempfile.mkdtemp())
        (root / "mmlab").mkdir()
        (root / "mmlab" / "__init__.py").write_text("import bibliotheque_absente_xyz\n")
        (root / "mmlab" / "protocol.py").write_text("")
        with self.assertRaises(DependencyError) as cm:
            BridgeRunner("", root).run("ping", [])
        self.assertEqual(cm.exception.module, "bibliotheque_absente_xyz")
        self.assertIn("Paramètres", str(cm.exception))


class TestExecutableAndIcon(unittest.TestCase):
    def test_exe_is_never_taken_for_a_python(self):
        """Dans MMLab.exe (PyInstaller), sys.executable est l'exécutable lui-même : il ne doit jamais servir à lancer le modèle."""
        from unittest import mock

        root = Path(tempfile.mkdtemp())
        with mock.patch.object(sys, "frozen", True, create=True):
            self.assertEqual(python_executable("", root), "")
            self.assertEqual(python_executable("/x/python", root), "/x/python")
            self.assertNotIn("", pythons.candidates(root))
            with self.assertRaises(BridgeError) as cm:
                BridgeRunner("", root).run("ping", [])
            self.assertIn("Aucun Python", str(cm.exception))

    def test_real_ico_file(self):
        import struct

        ico = paths.asset("mmlab.ico").read_bytes()
        reserved, kind, count = struct.unpack("<HHH", ico[:6])
        self.assertEqual((reserved, kind, count), (0, 1, 10))
        sizes = []
        for i in range(count):
            w, h, _, _, _planes, bpp, size, off = struct.unpack("<BBBBHHII", ico[6 + 16 * i:22 + 16 * i])
            sizes.append(w or 256)
            self.assertEqual(ico[off:off + 8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(bpp, 32)
        self.assertEqual(sizes, [16, 20, 24, 32, 40, 48, 64, 96, 128, 256])
        self.assertTrue(paths.asset("mmlab.png").read_bytes().startswith(b"\x89PNG"))

    def test_build_scripts_are_present_and_windows_formatted(self):
        for name in ("Construire_exe.bat", "Creer_raccourci.bat"):
            raw = (ROOT / name).read_bytes()
            self.assertIn(b"\r\n", raw)  # fins de ligne Windows (sinon « goto » peut mal fonctionner)
            self.assertTrue(raw.isascii())
        ps = (ROOT / "tools" / "creer_raccourci.ps1").read_bytes()
        self.assertTrue(ps.startswith(b"\xef\xbb\xbf"))  # BOM : PowerShell 5.1 lit sinon le fichier en ANSI
        self.assertIn(b"mmlab.ico", ps)
        self.assertIn(b"--add-data", (ROOT / "Construire_exe.bat").read_bytes())


class TestStoreProfilesWelcome(unittest.TestCase):
    def test_history_and_days(self):
        s = ChatStore(Path(tempfile.mkdtemp()) / "h.sqlite")
        c1 = s.create_chat("offline", "crypto", "Crypto", "crypto")
        c2 = s.create_chat("speed", "crypto", "Crypto", "crypto")
        s.add_message(c1, "user", "text", "Bitcoin")
        s.add_message(c1, "assistant", "result", {"kind": "prediction", "x": 1})
        self.assertEqual(s.get_chat(c1)["n_messages"], 2)
        self.assertEqual(s.messages(c1)[1]["content"]["x"], 1)
        days = s.days()
        self.assertEqual(days[0]["chats"], 2)
        self.assertEqual(s.delete_chats(days[0]["ids"]), 2)
        self.assertEqual(s.list_chats(), [])

    def test_profiles(self):
        b = ProfileBook(Path(tempfile.mkdtemp()) / "p.json")
        self.assertEqual([p.id for p in b.profiles], ["crypto", "actions", "etf", "forex"])
        self.assertEqual(b.get("etf").model_market, "equity")  # le modèle n'a pas de marché « etf »
        self.assertTrue(b.get("crypto").can_auto_download and not b.get("actions").can_auto_download)
        p = b.add("Crypto test", "crypto")
        self.assertNotEqual(p.root(), b.get("crypto").root())
        with self.assertRaises(ValueError):
            b.add("crypto", "crypto")

    def test_welcome_phrases(self):
        seen = set()
        for h in range(0, 24, 3):
            for d in range(1, 29):
                seen.add(pick_phrase(datetime(2026, 11, d, h, 30), "Marc"))
        self.assertGreaterEqual(len(seen), 20)
        for p in seen:
            self.assertNotIn("{", p)
        self.assertEqual(pick_phrase(datetime(2026, 12, 25, 10), "Marc"), pick_phrase(datetime(2026, 12, 25, 10, 40), "Marc"))  # stable dans l'heure


@unittest.skipUnless(MODEL_ROOT and FIXTURE, "dossier du modèle ou données synthétiques introuvables (définir MMLAB_MODEL_ROOT)")
class TestPipelineWithRealModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="mmlabpipe_"))
        cls.settings = Settings(model_root=str(MODEL_ROOT), downloads_dir=str(cls.tmp / "dl"), final_bars=1000, fast_training=True)
        cls.book = ProfileBook(cls.tmp / "profiles.json")
        cls.profile = cls.book.get("crypto")
        cls.profile.root = lambda base=None, _t=cls.tmp: _t / "models" / "crypto"  # noqa: E731  (espace de travail isolé pour le test)
        # « Binance » sert les données synthétiques du modèle, au format klines
        rows = [line.split(",") for line in Path(FIXTURE).read_text().splitlines()]
        rows = [[int(r[0]), *r[1:6], int(r[6]), *r[7:]] for r in rows]
        cls.rows = rows
        cls.pipe = Pipeline(cls.settings, ChatStore(cls.tmp / "h.sqlite"), fetch=fake_fetch_factory(rows),
                            mistral_post=lambda url, headers, body: {"choices": [{"message": {"content": json.dumps(cls._echo(body))}}]}, api_key=lambda: "k")

    @staticmethod
    def _echo(body):  # un « Mistral » fidèle : renvoie la phrase modèle telle quelle
        user = json.loads(body["messages"][1]["content"])
        return {"phrase": user["phrase_modele"], "erreur": False, "details": []}

    def test_1_unrecognised_market_is_a_user_error(self):
        with self.assertRaises(UserError) as cm:
            self.pipe.query(self.profile, "offline", "quel temps fait-il")
        self.assertIn("pas reconnu", str(cm.exception))

    def test_2_unknown_symbol_is_a_user_error(self):
        with self.assertRaises(UserError) as cm:
            self.pipe.query(self.profile, "offline", "nope/usdt")
        self.assertIn("ne connaît pas", str(cm.exception))

    def test_3_query_before_training_gives_no_prediction(self):
        events = []
        r = self.pipe.query(self.profile, "offline", "Bitcoin", emit=events.append)
        self.assertEqual(r["kind"], "prediction")
        self.assertEqual(r["verdict"]["kind"], "no_champion")
        self.assertEqual(r["symbol"], "BTCUSDT")
        self.assertTrue(any("Téléchargement" in e.get("text", "") for e in events))
        self.assertTrue(list((self.tmp / "dl" / "MMLab").glob("BTCUSDT_1d_*.csv")))  # dossier Téléchargements/MMLab

    def test_4_training_then_prediction_in_both_modes(self):
        events = []
        t = self.pipe.train(self.profile, "Bitcoin", emit=events.append)
        self.assertEqual(t["result"]["status"], "PROMOTE")  # signal synthétique construit pour être détectable
        self.assertEqual(t["stats"]["criteria_total"], 12)
        self.assertTrue(any(e.get("type") == "progress" for e in events) or t["seconds"] < 3)
        self.assertGreater(self.pipe.store.training_totals(self.profile.id)["candles"], 0)
        off = self.pipe.query(self.profile, "offline", "Bitcoin")
        self.assertEqual(off["verdict"]["kind"], "prediction")
        self.assertTrue(off["review"]["ok"])
        self.assertFalse(off["error_flag"] and not off["verdict"]["errors"])
        kinds = {c["kind"] for c in off["charts"]}
        self.assertTrue({"line", "bars", "reliability"} <= kinds, kinds)
        speed = self.pipe.query(self.profile, "speed", "Bitcoin")
        self.assertIsNone(speed["review"])  # Speed : jamais d'appel à Mistral
        self.assertEqual(speed["verdict"]["phrase"], off["verdict"]["phrase"])  # même verdict : Mistral ne décide de rien

    def test_5_progress_reader_is_read_only(self):
        lp = self.profile.workspace_dir() / "protocol_ledger.sqlite"
        if lp.exists():
            p = ledger_progress(lp)
            self.assertGreaterEqual(p["trials"], 0)
        self.assertEqual(ledger_progress(self.tmp / "absent.sqlite")["trials"], 0)

    def test_6_csv_import_and_non_crypto_profile(self):
        actions = self.book.get("actions")
        actions.root = lambda base=None, _t=self.tmp: _t / "models" / "actions"
        with self.assertRaises(UserError) as cm:
            self.pipe.query(actions, "offline", "Apple")
        self.assertIn("CSV", str(cm.exception))
        r = self.pipe.query(actions, "speed", "SPYSYN", csv_path=FIXTURE)
        self.assertEqual(r["symbol"], "SPYSYN")
        self.assertEqual(r["verdict"]["kind"], "no_champion")  # pas encore entraîné pour les actions

    def test_7_detect_format(self):
        self.assertEqual(detect_format(FIXTURE)[0], "binance_klines")
        p = self.tmp / "y.csv"
        p.write_text("Date,Open,High,Low,Close,Adj Close,Volume\n2020-01-02,1,2,0.5,1.5,1.5,10\n")
        self.assertEqual(detect_format(p)[0], "yahoo")
        p.write_text("time,open,high,low,close\n2020-01-02,1,2,0.5,1.5\n")
        self.assertEqual(detect_format(p), ("generic", ["date_col=time"]))
        p.write_text("Date;Open;High\n1;2;3\n")
        with self.assertRaises(UserError):
            detect_format(p)

    def test_8_cancel_stops_the_process(self):
        cancel = threading.Event()
        threading.Timer(0.4, cancel.set).start()
        from mmlab_gui.core.runner import Cancelled
        t0 = time.time()
        with self.assertRaises(Cancelled):
            self.pipe.runner().run("ping", [], cancel=cancel)
        self.assertLess(time.time() - t0, 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
