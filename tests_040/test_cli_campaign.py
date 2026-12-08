"""Commandes `campaign run | status | pause | reset` (source « dossier de fichiers » : aucun réseau)."""
import contextlib
import io
import unittest
from unittest import mock

import helpers040 as H
import test_cli_paths as T
from fake_binance import NOW, FakeBinance

from mmlab import __main__ as cli


def _run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(list(argv))
    return rc, out.getvalue(), err.getvalue()


class TestCampaignCommands(unittest.TestCase):
    def test_run_status_resume_pause_reset(self):
        home = H.tmpdir()
        folder = home / "forex_csv"
        T._write_forex_files(folder, 8, yahoo=True)
        common = ["--profile", "forexdemo", "--market", "fx", "--interval", "1d", "--source", "folder", "--folder", str(folder), "--format", "yahoo", "--home", str(home)]
        rc, out, err = _run("campaign", "run", *common, "--train-every", "0", "--final-bars", "250", "--fast-final")
        self.assertEqual(rc, 0, out + err)
        self.assertIn("TERMINÉE", out)
        self.assertIn("8 marchés importés", out)
        rc, out, _ = _run("campaign", "status", "--profile", "forexdemo", "--home", str(home))
        self.assertEqual(rc, 0)
        self.assertIn("8 importés", out)
        self.assertIn("Phase : done", out)
        rc, out, _ = _run("campaign", "run", *common, "--train-every", "0", "--final-bars", "250", "--fast-final")  # même commande : reprise, rien à refaire
        self.assertEqual(rc, 0)
        self.assertIn("TERMINÉE", out)
        rc, out, _ = _run("campaign", "pause", "--profile", "forexdemo", "--home", str(home))
        self.assertEqual(rc, 0)
        self.assertIn("Aucune campagne en cours", out)
        rc, _, err = _run("campaign", "reset", "--profile", "forexdemo", "--home", str(home))
        self.assertEqual(rc, 1)
        self.assertIn("--yes", err)
        rc, out, _ = _run("campaign", "reset", "--profile", "forexdemo", "--home", str(home), "--yes")
        self.assertEqual(rc, 0)
        rc, out, _ = _run("campaign", "status", "--profile", "forexdemo", "--home", str(home))
        self.assertIn("Aucune campagne", out)

    def test_predict_and_status_find_everything_from_the_profile_name(self):
        home = H.tmpdir()
        folder = home / "fx_csv"
        T._write_forex_files(folder, 8, yahoo=True)
        common = ["--profile", "fxp", "--market", "fx", "--interval", "1d", "--source", "folder", "--folder", str(folder), "--format", "yahoo", "--home", str(home)]
        self.assertEqual(_run("campaign", "run", *common, "--train-every", "0", "--final-bars", "250", "--fast-final")[0], 0)
        rc, out, err = _run("predict", "--profile", "fxp", "--home", str(home), "--symbol", "PAIR00=X")
        self.assertEqual(rc, 0, out + err)
        self.assertIn('"status": "ok"', out)
        self.assertIn('"market": "fx"', out)  # le marché vient de la campagne, pas d'une valeur par défaut
        rc, out, _ = _run("status", "--profile", "fxp", "--home", str(home))
        self.assertEqual(rc, 0)
        self.assertIn("fx_POOL_h1d1o", out)
        self.assertIn("modèle en place", out)

    def test_refresh_downloads_the_latest_4h_candles_of_that_market_then_predicts(self):
        home = H.tmpdir()
        syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "XRPUSDT", "DOGEUSDT"]
        api = FakeBinance({s: 3100 for s in syms}, "4h", signal=0.0, seed=17, now=NOW)
        with mock.patch("mmlab.universe._http_get", api), mock.patch("mmlab.campaign._http_get", api):
            from mmlab.campaign import Campaign, CampaignConfig

            c = Campaign.open_or_create(CampaignConfig.for_profile("crypto4h", top=6, train_every=0, final_bars=60, fast_final=True, request_pause=0.0), home, http_get=api, now_ms=lambda: NOW, say=lambda m: None)
            self.assertTrue(c.run()["done"])
            before = api.klines_requests.get("BTCUSDT", 0)
            rc, out, err = _run("predict", "--profile", "crypto4h", "--home", str(home), "--symbol", "BTCUSDT", "--refresh")
        self.assertEqual(rc, 0, out + err)
        self.assertIn("bougies de 4h à jour", out)
        self.assertGreater(api.klines_requests["BTCUSDT"], before)  # le marché demandé a été retéléchargé
        self.assertIn('"market": "crypto4h"', out)
        self.assertIn('"status": "ok"', out)

    def test_wrong_folder_and_incoherent_options_are_explained(self):
        home = H.tmpdir()
        rc, _, err = _run("campaign", "run", "--profile", "x", "--market", "fx", "--source", "folder", "--folder", str(home / "vide"), "--home", str(home))
        self.assertEqual(rc, 1)
        self.assertIn("aucun fichier", err)
        rc, _, err = _run("campaign", "run", "--profile", "y", "--market", "crypto", "--interval", "4h", "--home", str(home))
        self.assertEqual(rc, 1)
        self.assertIn("incohérence", err)


if __name__ == "__main__":
    unittest.main()
