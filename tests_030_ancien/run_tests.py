"""Exécute tous les tests sans dépendance externe : `python tests/run_tests.py`.
Filtre facultatif par module : `python tests/run_tests.py test_stats_reference test_leakage`.
(Les tests sont aussi compatibles avec pytest : `pytest tests`.)"""
import importlib
import inspect
import pathlib
import sys
import time
import traceback
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


def main() -> int:
    warnings.simplefilter("ignore")
    passed, failed = 0, []
    only = set(sys.argv[1:])
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        if only and path.stem not in only:
            continue
        mod = importlib.import_module(path.stem)
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if not name.startswith("test_"):
                continue
            t = time.time()
            try:
                fn()
                passed += 1
                print(f"  OK   {path.stem}::{name} ({time.time() - t:.1f}s)")
            except Exception:
                failed.append(f"{path.stem}::{name}")
                print(f"  ÉCHEC {path.stem}::{name}\n{traceback.format_exc()}")
    print(f"\n{passed} test(s) réussi(s), {len(failed)} échec(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
