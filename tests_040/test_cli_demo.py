"""Le parcours de premier contact : les deux démonstrations de l'installation, l'une après l'autre dans le même dossier."""
import contextlib
import io
import pathlib
import unittest

import helpers040 as H

from mmlab.__main__ import main


def _run(*argv):
    buf, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        rc = main(list(argv))
    return rc, buf.getvalue(), err.getvalue()


class TestDemoPath(unittest.TestCase):
    def test_the_two_documented_demos_in_a_row_give_the_documented_answers(self):
        out = str(H.tmpdir() / "sortie_demo")
        rc1, o1, _ = _run("demo", "--signal", "0.0", "--assets", "14", "--out", out)
        rc2, o2, _ = _run("demo", "--signal", "0.6", "--assets", "14", "--out", out)  # même dossier, comme dans le guide d'installation
        self.assertEqual((rc1, rc2), (0, 0))
        # contrôle négatif : modèle conservé, avantage non démontré, fenêtre finale intacte
        self.assertIn("INSUFFICIENT_EVIDENCE", o1)
        self.assertIn("conservé", o1)
        self.assertIn("intact", o1)
        # contrôle positif : l'avantage planté est retrouvé ET confirmé (la première démonstration ne contamine pas la seconde)
        self.assertIn("PROMOTE", o2)
        self.assertIn("réinitialisé", o2)

    def test_demo_never_wipes_a_folder_it_did_not_create(self):
        d = H.tmpdir() / "important"
        (d / "espace").mkdir(parents=True)
        (d / "espace" / "precieux.txt").write_text("à ne pas effacer", encoding="utf-8")
        rc, _, err = _run("demo", "--assets", "6", "--out", str(d))
        self.assertEqual(rc, 1)
        self.assertIn("rien n'a été effacé", err)
        self.assertTrue((d / "espace" / "precieux.txt").exists())


if __name__ == "__main__":
    unittest.main()
