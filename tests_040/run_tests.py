"""Lance toute la suite : python tests/run_tests.py   (ou : python -m unittest discover -s tests)"""
import pathlib
import sys
import unittest

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here))
sys.path.insert(0, str(here.parent))
from mmlab.__main__ import check_dependencies, dependency_help  # noqa: E402  (n'importe que le strict nécessaire)

_states = check_dependencies()
if not all(s["ok"] for s in _states):
    print(dependency_help(_states))
    raise SystemExit(3)
suite = unittest.defaultTestLoader.discover(str(here), pattern="test_*.py")
res = unittest.TextTestRunner(verbosity=1).run(suite)
raise SystemExit(0 if res.wasSuccessful() else 1)
