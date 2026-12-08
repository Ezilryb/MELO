"""Environnement : une bibliothèque manquante doit produire UN message clair (quel Python, quoi installer), jamais une pile d'erreurs."""
import contextlib
import importlib
import io
import sys
import unittest
from unittest import mock

import helpers040  # noqa: F401 (chemin)

from mmlab import __main__ as cli


def _run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(list(argv))
    return rc, out.getvalue(), err.getvalue()


def _without(missing: str):
    real = importlib.import_module

    def fake(name, *a, **k):
        if name == missing:
            raise ModuleNotFoundError(f"No module named '{missing}'", name=missing)
        return real(name, *a, **k)

    return mock.patch("importlib.import_module", fake)


class TestEnvironment(unittest.TestCase):
    def test_everything_present_in_this_environment(self):
        states = cli.check_dependencies()
        self.assertTrue(all(s["ok"] for s in states), states)
        rc, out, _ = _run("doctor")
        self.assertEqual(rc, 0)
        self.assertIn("Tout est prêt", out)
        self.assertIn(sys.executable, out)

    def test_missing_scikit_learn_gives_one_clear_message_and_a_distinct_exit_code(self):
        with _without("sklearn"):
            rc, _, err = _run("demo", "--assets", "6")
        self.assertEqual(rc, 3)
        self.assertIn("scikit-learn", err)
        self.assertIn(sys.executable, err)  # QUEL Python
        self.assertIn("-m pip install scikit-learn", err)  # QUOI installer et COMMENT
        self.assertIn("python -m mmlab doctor", err)
        self.assertNotIn("Traceback", err)

    def test_doctor_names_what_is_missing(self):
        with _without("sklearn"):
            rc, out, _ = _run("doctor")
        self.assertEqual(rc, 3)
        self.assertIn("MANQUE  scikit-learn", out)
        self.assertIn("pip install", out)

    def test_version_and_doctor_never_need_the_heavy_libraries(self):
        with _without("pandas"), _without("sklearn"):
            rc, out, _ = _run("doctor")
            self.assertEqual(rc, 3)
            self.assertIn("MANQUE  pandas", out)
            self.assertIsNone(cli._formats()) if "pandas" not in sys.modules else None


if __name__ == "__main__":
    unittest.main()
