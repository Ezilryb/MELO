"""Trouver, vérifier et équiper le Python qui exécute le modèle.

Le modèle a besoin de numpy, pandas, scipy, scikit-learn et joblib. Le Python qui lance l'interface (celui qui a PySide6) n'est pas
forcément celui-là : ce module cherche un interpréteur qui a tout (environnement virtuel du modèle, lanceur `py` de Windows, installations
usuelles), le vérifie sans rien afficher, et peut installer les dépendances manquantes avec pip.
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from .runner import hidden_process_kwargs, python_executable

REQUIRED = ("numpy", "pandas", "scipy", "sklearn", "joblib")
PIP_NAMES = {"sklearn": "scikit-learn"}
FALLBACK_PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]
_PROBE = (
    "import sys, json, importlib\n"
    "miss = []\n"
    f"for m in {REQUIRED!r}:\n"
    "    try:\n"
    "        importlib.import_module(m)\n"
    "    except Exception:\n"
    "        miss.append(m)\n"
    "print(json.dumps({'version': sys.version.split()[0], 'missing': miss}))\n"
)


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}, **hidden_process_kwargs())


def probe(python: str, timeout: float = 45.0) -> dict:
    """Interroge un interpréteur : {python, ok, version, missing[], error}. Ne lève jamais."""
    out = {"python": python, "ok": False, "version": "", "missing": list(REQUIRED), "error": None}
    try:
        r = _run([python, "-c", _PROBE], timeout)
        line = (r.stdout.strip().splitlines() or [""])[-1]
        data = json.loads(line)
        out.update(version=data["version"], missing=data["missing"], ok=not data["missing"])
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
        out["error"] = f"{type(e).__name__} : {e}"
    return out


def parse_py_launcher(text: str) -> list[str]:
    """Extrait les chemins `python.exe` de la sortie de `py -0p` (lanceur Python de Windows)."""
    return [m.group(0) for m in re.finditer(r"[A-Za-z]:\\[^\r\n\"]*?python\.exe", text or "", flags=re.IGNORECASE)]


def _venv_pythons(root: Path) -> list[str]:
    rel = [Path("Scripts") / "python.exe"] if os.name == "nt" else [Path("bin") / "python"]
    out = []
    for base in (root, root.parent):
        for name in (".venv", "venv", "env"):
            for r in rel:
                p = base / name / r
                if p.exists():
                    out.append(str(p))
    return out


def candidates(model_root: Path | str | None = None) -> list[str]:
    """Interpréteurs à essayer, par ordre de préférence, sans doublons."""
    found: list[str] = []
    if model_root:
        found += _venv_pythons(Path(model_root))
    if os.name == "nt":
        try:
            r = _run(["py", "-0p"], 15)
            found += parse_py_launcher(r.stdout + r.stderr)
        except (OSError, subprocess.SubprocessError):
            pass
        for pattern in (os.path.expandvars(r"%LOCALAPPDATA%\Programs\Python\Python3*\python.exe"), r"C:\Python3*\python.exe",
                        os.path.expandvars(r"%ProgramFiles%\Python3*\python.exe")):
            found += sorted(glob.glob(pattern), reverse=True)
    for name in ("python", "python3"):
        w = shutil.which(name)
        if w:
            found.append(w)
    found.append(python_executable(""))  # vide dans l'exécutable : le .exe n'est pas un Python
    seen, out = set(), []
    for p in found:
        if not p:
            continue
        key = os.path.normcase(os.path.abspath(p))
        if key in seen or "windowsapps" in key:  # l'alias du Microsoft Store n'est pas un vrai Python
            continue
        seen.add(key)
        out.append(p)
    return out


def detect(model_root: Path | str | None = None, exclude: set[str] | None = None, on_try: Callable[[str], None] | None = None) -> dict | None:
    """Premier interpréteur qui possède toutes les dépendances du modèle (résultat de `probe`), ou None."""
    skip = {os.path.normcase(os.path.abspath(x)) for x in (exclude or set())}
    for p in candidates(model_root):
        if os.path.normcase(os.path.abspath(p)) in skip:
            continue
        if on_try:
            on_try(p)
        info = probe(p)
        if info["ok"]:
            return info
    return None


def install_plan(python: str, version: str, model_root: Path | str | None) -> tuple[list[str], str]:
    """Commande pip à lancer. Si le Python est un 3.12 (version testée du modèle) et que `requirements-lock.txt` existe, on installe les versions testées."""
    base = [python, "-m", "pip", "install", "--disable-pip-version-check"]
    root = Path(model_root) if model_root else None
    if root and version.startswith("3.12") and (root / "requirements-lock.txt").exists():
        return base + ["-r", str(root / "requirements-lock.txt")], "versions testées du modèle (requirements-lock.txt)"
    if root and (root / "requirements.txt").exists():
        return base + ["-r", str(root / "requirements.txt")], "requirements.txt du modèle (versions minimales, non testées par son auteur)"
    return base + FALLBACK_PACKAGES, "numpy, pandas, scipy, scikit-learn, joblib"


def run_pip(cmd: list[str], on_line: Callable[[str], None], cancel=None) -> int:
    """Lance pip dans un processus caché et relaie chaque ligne. Retourne le code de sortie."""
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}, **hidden_process_kwargs())
    try:
        for line in proc.stdout:  # type: ignore[union-attr]
            if cancel is not None and cancel.is_set():
                proc.terminate()
                break
            if line.strip():
                on_line(line.strip())
        return proc.wait(timeout=600)
    finally:
        if proc.poll() is None:
            proc.kill()
        try:
            proc.stdout.close()  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass


__all__ = ["REQUIRED", "probe", "parse_py_launcher", "candidates", "detect", "install_plan", "run_pip", "sys"]
