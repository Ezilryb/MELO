"""Test de fumée de la couche interface.

• Sans PySide6 installé : exécuté contre un faux Qt (tests/qt_stub.py) — vérifie les noms, les signaux et la logique des pages.
• Avec PySide6 installé : exécuté pour de vrai en mode hors écran (QT_QPA_PLATFORM=offscreen) — vérifie aussi l'usage de l'API Qt.

Dans les deux cas le pipeline et le modèle sont RÉELS ; seuls Binance et Mistral sont simulés. Lancer : python -m unittest tests.test_ui_smoke -v
"""
from __future__ import annotations

import glob
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

try:
    import PySide6  # noqa: F401  (vrai Qt)

    REAL_QT = True
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
except ImportError:
    import qt_stub

    qt_stub.install()
    REAL_QT = False

from test_core import FIXTURE, MODEL_ROOT, fake_fetch_factory  # noqa: E402

APP = None
if REAL_QT:
    from PySide6.QtWidgets import QApplication

    APP = QApplication.instance() or QApplication([])


def pump(cond, timeout: float = 90.0) -> bool:
    """Attend qu'une condition devienne vraie en laissant tourner la boucle d'événements (nécessaire avec le vrai Qt)."""
    end = time.time() + timeout
    while time.time() < end:
        if APP:
            APP.processEvents()
        if cond():
            return True
        time.sleep(0.05)
    return False


@unittest.skipUnless(MODEL_ROOT and FIXTURE, "dossier du modèle ou données synthétiques introuvables (définir MMLAB_MODEL_ROOT)")
class TestUiSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="mmlabui_smoke_"))
        os.environ["MMLAB_UI_HOME"] = str(cls.tmp / "home")
        from mmlab_gui import i18n
        from mmlab_gui.ui import theme
        from mmlab_gui.ui.context import AppContext
        from mmlab_gui.ui.main_window import MainWindow

        i18n.set_language("fr")
        if APP:
            APP.setStyleSheet(theme.qss())
        cls.ctx = AppContext.create()
        s = cls.ctx.settings
        s.model_root, s.downloads_dir, s.final_bars, s.fast_training = str(MODEL_ROOT), str(cls.tmp / "dl"), 1000, True
        rows = [line.split(",") for line in Path(FIXTURE).read_text().splitlines()]
        rows = [[int(r[0]), *r[1:6], int(r[6]), *r[7:]] for r in rows]
        p = cls.ctx.pipeline
        p._fetch = fake_fetch_factory(rows)
        p._api_key = lambda: "test-key"
        p._mistral_post = lambda url, headers, body: {"choices": [{"message": {"content": json.dumps(
            {"phrase": json.loads(body["messages"][1]["content"])["phrase_modele"], "erreur": False, "details": []})}}]}
        cls.win = MainWindow(cls.ctx)

    def _submit_and_wait(self, text: str):
        page = self.win.chat
        appended: list = []
        orig = page._append
        page._append = lambda w, scroll=True: appended.append(w)
        try:
            page._submit(text)
            self.assertTrue(pump(lambda: not (page.job and page.job.running()) and any(type(w).__name__ in ("ResultCard", "ErrorCard") for w in appended)), "la requête n'a pas abouti")
        finally:
            page._append = orig
        return appended

    def test_1_window_and_sidebar(self):
        self.assertEqual(self.win.windowTitle(), "MMLab") if REAL_QT else None
        self.win.sidebar.refresh([{"id": "abc123def456", "title": "Bitcoin", "mode": "speed", "created_at": "2026-11-21T10:00:00+00:00", "n_messages": 2}])
        sb = self.win.sidebar
        sb.set_collapsed(True, animate=False)
        # repliée : la barre latérale disparaît entièrement (rien de visible, rien de sélectionnable) ; le bouton qui la rouvre est dans la barre du haut
        self.assertTrue(sb.isHidden())
        self.assertFalse(self.win.topbar.open_btn.isHidden())
        sb.set_collapsed(False, animate=False)
        self.assertFalse(sb.isHidden())
        self.assertTrue(self.win.topbar.open_btn.isHidden())
        self.win.show_settings()
        self.win.show_training()
        self.win.show_chat(new=True, mode="speed")
        self.assertEqual(self.win.chat.mode, "speed")
        self.win.show_chat(new=True, mode="offline")

    def test_1b_status_pill_reflects_whether_the_model_really_starts(self):
        w = self.win
        self.assertTrue(pump(lambda: w._model_state[0] == "ready"), w._model_state)  # le Python du test a toutes les dépendances
        if os.name != "nt":  # un Python sans scikit-learn : la pastille doit le dire (et ne pas afficher « prêt »)
            fake = self.tmp / "fakepython"
            fake.write_text('#!/bin/sh\necho \'{"version": "3.9.0", "missing": ["sklearn"]}\'\n')
            fake.chmod(0o755)
            self.ctx.settings.python_path = str(fake)
            w.check_model()
            self.assertTrue(pump(lambda: w._model_state[0] == "broken"), w._model_state)
            self.assertIn("sklearn", w._model_state[1])
            self.ctx.settings.python_path = ""
            w._model_job.join(30)
            w.check_model()
            self.assertTrue(pump(lambda: w._model_state[0] == "ready"), w._model_state)

    def test_2_query_before_training_explains_there_is_no_prediction(self):
        appended = self._submit_and_wait("Bitcoin")
        names = [type(w).__name__ for w in appended]
        self.assertEqual(names[:2], ["UserBubble", "ThinkingBlock"])
        self.assertIn("ResultCard", names, names)
        chats = self.ctx.store.list_chats()
        self.assertEqual(chats[0]["title"], "Bitcoin")
        self.assertEqual(chats[0]["symbol"], "BTCUSDT")
        self.assertEqual(chats[0]["status"], "Aucune prédiction possible")
        self.assertEqual(chats[0]["n_messages"], 2)

    def test_3_training_page_download_then_train(self):
        tp = self.win.training
        tp.market_edit.setText("Bitcoin")
        tp._download()
        self.assertTrue(pump(lambda: not (tp.job and tp.job.running())))
        prof = tp.profile()
        self.assertIn("BTCUSDT", [d["symbol"] for d in self.ctx.pipeline.list_datasets(prof)])
        self.assertEqual(tp.selected_symbol, "BTCUSDT")
        tp._start()
        self.assertTrue(pump(lambda: not (tp.job and tp.job.running()) and self.ctx.store.training_totals(prof.id)["runs"] >= 1), "l'entraînement n'a pas abouti")
        totals = self.ctx.store.training_totals(prof.id)
        self.assertGreater(totals["candles"], 1000)
        self.assertTrue(any(c["mode"] == "training" for c in self.ctx.store.list_chats()))  # point vert dans l'historique
        tp.refresh_stats()

    def test_4_query_after_training_gives_prediction_and_reopen_chat(self):
        appended = self._submit_and_wait("Bitcoin")
        cards = [w for w in appended if type(w).__name__ == "ResultCard"]
        self.assertTrue(cards)
        last = [c for c in self.ctx.store.list_chats() if c["mode"] == "offline"][0]
        msgs = self.ctx.store.messages(last["id"])
        res = [m for m in msgs if m["role"] == "assistant"][-1]["content"]
        self.assertEqual(res["verdict"]["kind"], "prediction")
        self.assertTrue(res["review"]["ok"])
        self.assertTrue(res["charts"])
        self.win.open_chat(last["id"])  # recharge depuis l'historique
        for c in self.ctx.store.list_chats():
            self.win.open_chat(c["id"])  # y compris la séance d'entraînement

    def test_5_speed_mode_has_no_review(self):
        self.win.show_chat(new=True, mode="speed")
        appended = self._submit_and_wait("ETH")
        self.assertIn("ResultCard", [type(w).__name__ for w in appended])
        speed = [c for c in self.ctx.store.list_chats() if c["mode"] == "speed"][0]
        res = [m for m in self.ctx.store.messages(speed["id"]) if m["role"] == "assistant"][-1]["content"]
        self.assertIsNone(res["review"])

    def test_6_unrecognised_market_shows_an_error_card(self):
        self.win.show_chat(new=True, mode="offline")
        appended = self._submit_and_wait("quel temps fait-il")
        self.assertIn("ErrorCard", [type(w).__name__ for w in appended])

    def test_6b_missing_model_folder_is_reported_immediately(self):
        self.win.show_chat(new=True, mode="offline")
        s = self.ctx.settings
        s.resolved_model_root = lambda: None  # le dossier du modèle est introuvable
        try:
            appended = self._submit_and_wait("Bitcoin")
        finally:
            del s.resolved_model_root
        names = [type(w).__name__ for w in appended]
        self.assertEqual(names, ["UserBubble", "ErrorCard"], names)  # aucun téléchargement, aucune attente
        self.assertFalse(self.win.chat.job and self.win.chat.job.running())

    def test_7_settings_page(self):
        sp = self.win.settings_page
        sp.load()
        sp.user_name.setText("Marc")
        sp.quote.setText("usdc")
        sp.save()
        self.assertEqual(self.ctx.settings.user_name, "Marc")
        self.assertEqual(self.ctx.settings.quote_asset, "USDC")
        self.ctx.settings.quote_asset = "USDT"
        self.ctx.book.add("Crypto bis", "crypto")
        sp.refresh_models()
        self.win._on_data_changed()
        sp.refresh_storage()
        self.assertTrue(self.ctx.store.days())

    def test_8b_painting_code_runs(self):
        """Exécute le code de dessin (graphiques, cube, icônes) : sans Qt on appelle paintEvent, avec Qt on rend le widget hors écran."""
        from mmlab_gui.core import extract
        from mmlab_gui.ui.icons import make_icon
        from mmlab_gui.ui.widgets import ChartView, GlowDot, ThinkingCube

        for name in ("sidebar", "plus", "offline", "speed", "training", "settings", "mic", "send", "stop", "chevron_down", "chevron_right", "close", "file", "folder", "model",
                     "check", "warning", "info", "arrow_up", "arrow_down", "minus", "dot", "circle"):
            self.assertIsNotNone(make_icon(name, "#ffffff", 20))
        prof = self.ctx.book.get("crypto")
        specs = extract.study_charts(prof.studies_dir() / "BTCUSDT")
        self.assertEqual({s["kind"] for s in specs}, {"line", "bars", "reliability"})
        specs.append({"kind": "line", "title": "plat", "series": [{"name": "x", "values": [1.0, 1.0, 1.0]}], "hline": 0.5})
        specs.append({"kind": "candles", "title": "bougies", "candles": [[1.0, 1.2, 0.9, 1.1], [1.1, 1.3, 1.0, 1.05], [1.05, 1.1, 0.8, 0.9]]})
        specs.append({"kind": "line", "axes": False, "title": "volume", "series": [{"name": "v", "values": [0.8, 1.0, 1.4, 0.9]}]})
        from mmlab_gui.ui.cards import ProbBar
        from mmlab_gui.ui.widgets import ChartCard, LogoMark, chart_block

        self.assertIsNotNone(chart_block(specs))
        widgets = [ChartView(s) for s in specs] + [ChartCard(specs[0]), ThinkingCube(), GlowDot("#ffffff"), LogoMark(), ProbBar(0.72, "#3E7C4F")]
        for w in widgets:
            if REAL_QT:
                w.resize(640, max(w.height(), 120))
                self.assertFalse(w.grab().isNull())
            else:
                w.paintEvent(None)

    def test_8_storage_delete_by_range(self):
        ids = [i for d in self.ctx.store.days() for i in d["ids"]]
        self.assertGreater(len(ids), 1)
        self.ctx.store.delete_chats(ids)
        self.assertEqual(self.ctx.store.list_chats(), [])
        self.win.refresh_history()


    def test_9_theme_switch_rebuilds_the_window(self):
        """Papier & Encre (clair) ↔ Menthe fumée (sombre) : les palettes fournies s'appliquent, la fenêtre est reconstruite sans perdre l'historique."""
        from mmlab_gui.ui import theme

        self.assertEqual(theme.PALETTES["light"]["BG"], "#FAF7F2")
        self.assertEqual(theme.PALETTES["dark"]["PRIMARY"], "#86C3B1")
        sp = self.win.settings_page
        sp.load()
        sp.theme_combo.setCurrentIndex(sp.theme_combo.findData("light"))
        sp.save()
        self.assertEqual(self.ctx.settings.theme, "light")
        self.assertEqual(theme.NAME, "light")
        self.assertEqual((theme.BG, theme.PANEL, theme.TEXT, theme.PRIMARY, theme.ACCENT), ("#FAF7F2", "#FFFFFF", "#1A1A18", "#2C4A3B", "#C4552D"))
        self.assertIn("#FAF7F2", theme.qss())
        self.ctx.settings.theme = "dark"
        theme.apply("dark")
        self.assertEqual((theme.BG, theme.PANEL, theme.TEXT, theme.PRIMARY, theme.ACCENT), ("#131719", "#1B2224", "#E9F0EE", "#86C3B1", "#E98F6E"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
