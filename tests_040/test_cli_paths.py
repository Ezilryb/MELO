"""Chemins et importation de dossier : `%APPDATA%` fonctionne même sous PowerShell ; un dossier de fichiers forex s'importe et s'entraîne."""
import contextlib
import io
import os
import pathlib
import unittest
from unittest import mock

import helpers040 as H
import numpy as np
import pandas as pd

from mmlab import __main__ as cli
from mmlab.synthetic import make_asset


def _run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(list(argv))
    return rc, out.getvalue(), err.getvalue()


class TestPathExpansion(unittest.TestCase):
    def test_cmd_style_variables_are_expanded_by_the_program_itself(self):
        with mock.patch.dict(os.environ, {"MMLAB_T_BASE": str(H.tmpdir())}):
            out = cli.expand_path("%MMLAB_T_BASE%\\models\\forex\\store")
            self.assertTrue(out.startswith(os.environ["MMLAB_T_BASE"]))
            self.assertNotIn("%", out)
            self.assertEqual(cli.expand_path("$MMLAB_T_BASE/x"), os.environ["MMLAB_T_BASE"] + "/x")

    def test_unknown_variable_is_reported_not_turned_into_a_strange_folder(self):
        rc, _, err = _run("status", "--workspace", "%VARIABLE_QUI_N_EXISTE_PAS%\\espace")
        self.assertEqual(rc, 1)
        self.assertIn("Variable d'environnement inconnue", err)

    def test_workspace_given_with_a_variable_is_really_used(self):
        base = H.tmpdir()
        with mock.patch.dict(os.environ, {"MMLAB_T_BASE": str(base)}):
            rc, out, _ = _run("status", "--workspace", "%MMLAB_T_BASE%/ws", "--market", "crypto")
        self.assertEqual(rc, 0)
        self.assertIn(str(base), out)  # le chemin affiché est celui de la variable, pas un dossier littéral « %MMLAB_T_BASE% »
        self.assertIn("Aucun modèle entraîné", out)
        self.assertFalse(pathlib.Path("%MMLAB_T_BASE%").exists())

    def test_unknown_market_lists_what_the_store_contains(self):
        root = H.tmpdir()
        store, symbols = H.make_store(root, n_assets=3, signal=0.0, seed=91)
        rc, _, err = _run("data-verify", "--store", str(store), "--symbol", "FAUTEDEFRAPPE")
        self.assertEqual(rc, 1)
        self.assertIn("absent du dépôt", err)
        self.assertIn(symbols[0], err)  # on montre ce qui existe
        rc, _, err = _run("data-audit", "--store", str(root / "vide"), "--out", str(root / "a"))
        self.assertEqual(rc, 1)
        self.assertIn("Aucun marché", err)

    def test_predict_without_a_trained_model_explains_itself(self):
        rc, _, err = _run("predict", "--store", str(H.tmpdir()), "--workspace", str(H.tmpdir() / "vide"), "--symbol", "X")
        self.assertEqual(rc, 1)
        self.assertIn("Aucun modèle entraîné", err)


def _write_forex_files(folder: pathlib.Path, n: int, yahoo: bool):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        df = make_asset(900 + i, 1100, "2020-01-01")
        df = df[df.index.dayofweek < 5]  # forex : jours ouvrés
        out = pd.DataFrame({"Date": df.index.strftime("%Y-%m-%d"), "Open": df["open"] / 100 + 1.0, "High": df["high"] / 100 + 1.0, "Low": df["low"] / 100 + 1.0, "Close": df["close"] / 100 + 1.0})
        if yahoo:
            out["Adj Close"] = out["Close"]
            out["Volume"] = 0
        out.to_csv(folder / f"PAIR{i:02d}=X.csv" if yahoo else folder / f"pair{i:02d}.csv", index=False)


class TestImportDirectory(unittest.TestCase):
    def test_yahoo_style_forex_folder_is_imported_audited_and_trained(self):
        root = H.tmpdir()
        _write_forex_files(root / "forex", 8, yahoo=True)
        store, ws = root / "store", root / "ws"
        rc, out, err = _run("data-import-dir", "--dir", str(root / "forex"), "--market", "fx", "--format", "yahoo", "--source", "test", "--license", "test", "--store", str(store))
        self.assertEqual(rc, 0, out + err)
        self.assertIn("8 marché(s) importé(s) sur 8", out)
        manifests = sorted(p.stem for p in (store / "manifests").glob("*.json"))
        self.assertEqual(manifests[0], "PAIR00=X")  # le symbole est le nom du fichier
        rc, out, err = _run("study", "--store", str(store), "--market", "fx", "--fast", "--final-bars", "250", "--out", str(ws))
        self.assertEqual(rc, 0, out + err)
        self.assertTrue(any(s in out for s in ("PROMOTE", "INSUFFICIENT_EVIDENCE", "KEEP_CHAMPION")))
        self.assertTrue((ws / "studies" / "PAIR00=X" / "validation_report.html").exists())
        # prédiction sur un marché de forex dont le fichier n'a pas de volume (variables de volume vides)
        rc, out, err = _run("predict", "--store", str(store), "--workspace", str(ws), "--symbol", "PAIR00=X")
        self.assertEqual(rc, 0, out + err)
        self.assertIn('"status": "ok"', out)
        self.assertIn('"p_up_calibrated"', out)

    def test_stooq_style_files_and_an_empty_or_wrong_folder_are_explained(self):
        root = H.tmpdir()
        _write_forex_files(root / "forex", 2, yahoo=False)
        rc, out, _ = _run("data-import-dir", "--dir", str(root / "forex"), "--market", "fx", "--format", "stooq", "--source", "test", "--license", "test", "--store", str(root / "store"))
        self.assertEqual(rc, 0, out)
        self.assertIn("PAIR00", out)
        rc, _, err = _run("data-import-dir", "--dir", str(root / "inexistant"), "--market", "fx", "--format", "yahoo", "--source", "t", "--license", "t", "--store", str(root / "s2"))
        self.assertEqual(rc, 1)
        self.assertIn("Aucun fichier", err)


if __name__ == "__main__":
    unittest.main()
