"""Campagne reprenable : pause, arrêt brutal, extinction puis reprise, échecs, verrou, extension de l'univers — sans réseau (faux Binance)."""
import json
import time
import unittest

import helpers040 as H
from fake_binance import NOW, FakeBinance

from mmlab import universe as U
from mmlab.campaign import Campaign, CampaignConfig, CampaignError, describe
from mmlab.model_registry import ModelRegistry

U.RETRY_SCALE = 0.0
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "XRPUSDT", "DOGEUSDT"]


def cfg(profile="crypto4h", **kw):
    base = dict(top=6, train_every=3, final_bars=60, request_pause=0.0, max_attempts=2)
    base.update(kw)
    return CampaignConfig.for_profile(profile, **base)


def make(home, api, **kw):
    return Campaign.open_or_create(cfg(**kw), home, http_get=api, now_ms=lambda: NOW, say=lambda m: None)


class TestWholeRun(unittest.TestCase):
    def test_full_campaign_then_nothing_left_to_do(self):
        home = H.tmpdir()
        api = FakeBinance({s: 3100 for s in SYMS}, "4h", signal=0.6, seed=4)
        camp = make(home, api)
        s = camp.run()
        self.assertTrue(s["done"] and not s["paused"])
        self.assertEqual((s["imported"], s["pending"], s["failed"]), (6, 0, 0))
        kinds = [x["kind"] for x in s["sessions"]]
        self.assertEqual(kinds, ["intermediate", "final"])
        self.assertFalse(s["sessions"][0]["final_test_opened"])  # la séance intermédiaire ne consulte JAMAIS la fenêtre finale
        self.assertTrue(s["sessions"][1]["final_test_opened"])
        self.assertEqual(s["sessions"][1]["status"], "PROMOTE")
        # un seul regard sur la fenêtre finale pour toute la campagne
        import sqlite3

        con = sqlite3.connect(str(camp.dirs["workspace"] / "protocol_ledger.sqlite"))
        self.assertEqual(con.execute("select count(*) from openings where instrument='POOL:crypto4h'").fetchone()[0], 1)
        self.assertEqual(con.execute("select count(*) from trials where stage='candidate'").fetchone()[0], 3)  # seule la séance finale compte ses essais
        con.close()
        reg = ModelRegistry(camp.dirs["workspace"] / "registry", readonly=True)
        self.assertTrue(reg.champion("crypto4h_POOL_h1d1o")["confirmed"])
        reg.close()
        self.assertTrue((camp.dirs["workspace"] / "studies" / "BTCUSDT" / "validation_report.html").exists())
        # relancer ne refait rien
        calls = len(api.calls)
        s2 = make(home, api).run()
        self.assertTrue(s2["done"])
        self.assertEqual(len(api.calls), calls)
        self.assertEqual(len(s2["sessions"]), 2)
        self.assertIn("déjà terminée", (camp.cdir / "campaign.log").read_text(encoding="utf-8"))


class TestPauseAndResume(unittest.TestCase):
    def test_pause_between_markets_then_resume_never_redownloads(self):
        home = H.tmpdir()
        holder = {}

        def hook(sym, n):
            if sym == "ADAUSDT" and n == 1:  # 4e marché : pause demandée pendant son téléchargement
                holder["camp"]._stop = True

        api = FakeBinance({s: 3100 for s in SYMS}, "4h", signal=0.0, seed=5, on_klines=hook)
        c1 = make(home, api, train_every=0, final_session="never")
        holder["camp"] = c1
        s1 = c1.run()
        self.assertTrue(s1["paused"])
        self.assertEqual((s1["imported"], s1["pending"]), (4, 2))  # le marché en cours est terminé proprement avant de s'arrêter
        done_pages = {k: v for k, v in api.klines_requests.items()}
        # « extinction de l'ordinateur » : un tout nouvel objet relit l'état sur le disque
        c2 = make(home, api, train_every=0, final_session="never")
        s2 = c2.run()
        self.assertTrue(s2["done"])
        self.assertEqual((s2["imported"], s2["pending"]), (6, 0))
        for sym in SYMS[:4]:
            self.assertEqual(api.klines_requests[sym], done_pages[sym], f"{sym} a été retéléchargé")  # AUCUN travail refait
        for sym in SYMS:
            self.assertEqual(api.klines_requests[sym], api.pages(sym))

    def test_pause_during_a_training_session_abandons_it_cleanly_and_redoes_it(self):
        home = H.tmpdir()
        api = FakeBinance({s: 3100 for s in SYMS[:5]}, "4h", seed=6)
        c1 = Campaign.open_or_create(cfg(top=5, train_every=3, final_session="never"), home, http_get=api, now_ms=lambda: NOW, say=lambda m: None)
        orig = c1._session

        def session_with_pause(kind):
            c1._stop = True  # pause demandée juste avant la séance intermédiaire (après 3 marchés)
            return orig(kind)

        c1._session = session_with_pause
        s1 = c1.run()
        self.assertTrue(s1["paused"])
        self.assertEqual(s1["sessions"], [])  # aucune séance à moitié enregistrée
        self.assertEqual(c1.state["imported_since_session"], 3)  # le compteur n'a pas été remis à zéro : la séance sera refaite
        c2 = Campaign.open_or_create(cfg(top=5, train_every=3, final_session="never"), home, http_get=api, now_ms=lambda: NOW, say=lambda m: None)
        s2 = c2.run()
        self.assertTrue(s2["done"])
        self.assertEqual([(x["kind"], x["n_assets"]) for x in s2["sessions"]], [("intermediate", 4)])  # refaite à la reprise, sur les 4 marchés alors disponibles

    def test_pause_file_from_another_terminal(self):
        home = H.tmpdir()
        holder = {}

        def hook(sym, n):
            if sym == "ETHUSDT" and n == 1:
                Campaign.request_pause(holder["camp"].cdir)  # ce que fait `python -m mmlab campaign pause`

        api = FakeBinance({s: 3100 for s in SYMS}, "4h", seed=7, on_klines=hook)
        c = make(home, api, train_every=0, final_session="never")
        holder["camp"] = c
        s = c.run()
        self.assertTrue(s["paused"])
        self.assertEqual(s["imported"], 2)
        self.assertFalse(c.pause_file.exists())  # consommé : la reprise n'est pas bloquée par une vieille demande
        self.assertTrue(make(home, api, train_every=0, final_session="never").run()["done"])

    def test_hard_interrupt_keeps_everything_already_done(self):
        home = H.tmpdir()

        def hook(sym, n):
            if sym == "ADAUSDT" and n == 1:
                raise KeyboardInterrupt  # deuxième Ctrl+C : arrêt immédiat

        api = FakeBinance({s: 3100 for s in SYMS}, "4h", seed=8, on_klines=hook)
        with self.assertRaises(KeyboardInterrupt):
            make(home, api, train_every=0, final_session="never").run()
        st = Campaign.read_state(home / "models" / "crypto4h" / "campaign")
        self.assertEqual(sum(i["status"] == "imported" for i in st["items"]), 3)
        self.assertFalse((home / "models" / "crypto4h" / "campaign" / "campaign.lock").exists())  # verrou libéré malgré l'interruption
        api.on_klines = None
        self.assertTrue(make(home, api, train_every=0, final_session="never").run()["done"])


class TestFailuresAndLocks(unittest.TestCase):
    def test_failed_market_is_reported_and_can_be_retried(self):
        home = H.tmpdir()
        lengths = {s: 3100 for s in SYMS[:5]}  # DOGEUSDT est dans le classement mais le serveur ne le sert pas
        api = FakeBinance({**lengths, "DOGEUSDT": 3100}, "4h", seed=9)
        del api.lengths["DOGEUSDT"]  # le classement le contient (tickers) mais pas les bougies
        api.tickers = lambda: [{"symbol": s, "quoteVolume": str(1e9 / (i + 1))} for i, s in enumerate(SYMS)]
        c = make(home, api, train_every=0, final_session="never")
        s = c.run()
        self.assertTrue(s["done"])
        self.assertEqual((s["imported"], s["failed"]), (5, 1))
        self.assertEqual(s["failed_items"][0]["symbol"], "DOGEUSDT")
        self.assertEqual(s["failed_items"][0]["attempts"], 2)
        self.assertIn("ÉCHEC DOGEUSDT", describe(c.cdir))
        api.lengths["DOGEUSDT"] = 3100
        s2 = make(home, api, train_every=0, final_session="never").run(retry_failed=True)
        self.assertEqual((s2["imported"], s2["failed"]), (6, 0))

    def test_network_down_at_the_start_leaves_no_phantom_finished_campaign(self):
        import urllib.error

        home = H.tmpdir()
        down = {"on": True}
        api = FakeBinance({s: 3100 for s in SYMS[:3]}, "4h", seed=16)

        def flaky(url):
            if down["on"]:
                raise urllib.error.URLError("hors ligne")
            return api(url)

        c = Campaign.open_or_create(cfg(top=3, train_every=0, final_session="never"), home, http_get=flaky, now_ms=lambda: NOW, say=lambda m: None)
        with self.assertRaises(CampaignError):
            c.run()
        self.assertIsNone(Campaign.read_state(c.cdir))  # rien d'enregistré : pas de campagne « terminée » à 0 marché
        down["on"] = False
        c2 = Campaign.open_or_create(cfg(top=3, train_every=0, final_session="never"), home, http_get=flaky, now_ms=lambda: NOW, say=lambda m: None)
        s = c2.run()
        self.assertEqual((s["imported"], s["done"]), (3, True))

    def test_too_short_markets_are_set_aside_not_failed(self):
        home = H.tmpdir()
        api = FakeBinance({**{s: 3100 for s in SYMS[:4]}, "SHORTUSDT": 120}, "4h", seed=10)
        s = make(home, api, top=5, train_every=0, final_session="never").run()
        self.assertEqual((s["imported"], s["too_short"], s["failed"]), (4, 1, 0))

    def test_a_running_campaign_blocks_a_second_one_and_a_dead_lock_is_taken_over(self):
        home = H.tmpdir()
        api = FakeBinance({s: 3100 for s in SYMS[:3]}, "4h", seed=11)
        c = make(home, api, top=3, train_every=0, final_session="never")
        c.lock_file.write_text(json.dumps({"pid": 1, "host": "x", "started": "t", "heartbeat": time.time()}), encoding="utf-8")
        with self.assertRaises(CampaignError) as cm:
            c.run()
        self.assertIn("déjà en cours", str(cm.exception))
        c.lock_file.write_text(json.dumps({"pid": 1, "host": "x", "started": "t", "heartbeat": time.time() - 1000}), encoding="utf-8")  # arrêt brutal d'il y a longtemps
        self.assertTrue(c.run()["done"])
        self.assertFalse(c.lock_file.exists())

    def test_state_file_survives_a_corrupted_main_file(self):
        home = H.tmpdir()
        api = FakeBinance({s: 3100 for s in SYMS[:3]}, "4h", seed=12)
        c = make(home, api, top=3, train_every=0, final_session="never")
        c.run()
        (c.cdir / "state.json").write_text("{pas du json", encoding="utf-8")  # coupure de courant en pleine écriture
        st = Campaign.read_state(c.cdir)
        self.assertIsNotNone(st)  # la dernière version saine est relue
        self.assertEqual(len(st["items"]), 3)


class TestExtendAndSources(unittest.TestCase):
    def test_extending_the_universe_adds_markets_and_triggers_a_new_final_session(self):
        home = H.tmpdir()
        api = FakeBinance({s: 3100 for s in SYMS}, "4h", signal=0.6, seed=13)
        s1 = make(home, api, top=4, train_every=0).run()
        self.assertEqual((s1["imported"], len(s1["sessions"])), (4, 1))
        s2 = make(home, api, top=4, train_every=0).run(extend_top=6)
        self.assertEqual((s2["imported"], s2["pending"]), (6, 0))
        self.assertEqual([x["kind"] for x in s2["sessions"]], ["final", "final"])
        self.assertEqual([x["n_assets"] for x in s2["sessions"]], [4, 6])  # l'apprentissage s'étend : la trajectoire est conservée

    def test_daily_profile_fills_the_same_layout_as_the_interface(self):
        home = H.tmpdir()
        api = FakeBinance({s: 900 for s in SYMS[:6]}, "1d", signal=0.0, seed=14)
        c = Campaign.open_or_create(CampaignConfig.for_profile("crypto", top=6, train_every=0, final_session="never", request_pause=0.0), home, http_get=api, now_ms=lambda: NOW, say=lambda m: None)
        s = c.run()
        self.assertEqual(s["imported"], 6)
        self.assertEqual(c.dirs["store"], home / "models" / "crypto" / "store")  # même emplacement que le profil Crypto de l'interface
        m = json.loads((c.dirs["store"] / "manifests" / "BTCUSDT.json").read_text(encoding="utf-8"))
        self.assertEqual(m["market"], "crypto")

    def test_incoherent_interval_and_market_are_refused(self):
        with self.assertRaises(CampaignError):
            CampaignConfig.for_profile("x", market="crypto", interval="4h")
        with self.assertRaises(CampaignError):
            CampaignConfig.for_profile("x", market="crypto4h", interval="15m")

    def test_folder_source_imports_a_directory_and_resumes(self):
        import test_cli_paths as T

        home = H.tmpdir()
        folder = home / "forex"
        T._write_forex_files(folder, 8, yahoo=True)
        c = Campaign.open_or_create(CampaignConfig.for_profile("forex", market="fx", interval="1d", source="folder", folder=str(folder), folder_format="yahoo", train_every=0,
                                                              final_bars=250, fast_final=True, request_pause=0.0), home, say=lambda m: None)
        s = c.run()
        self.assertEqual((s["imported"], s["failed"]), (8, 0))
        self.assertEqual(len(s["sessions"]), 1)
        self.assertEqual(s["sessions"][0]["kind"], "final")
        s2 = Campaign.open_or_create(c.cfg, home, say=lambda m: None).run()
        self.assertEqual(len(s2["sessions"]), 1)  # reprise : rien à refaire

    def test_status_text(self):
        home = H.tmpdir()
        api = FakeBinance({s: 3100 for s in SYMS[:3]}, "4h", seed=15)
        c = make(home, api, top=3, train_every=0, final_session="never")
        c.run()
        txt = describe(c.cdir)
        self.assertIn("crypto4h", txt)
        self.assertIn("3 importés", txt)
        self.assertIn("Phase : done", txt)


if __name__ == "__main__":
    unittest.main()
