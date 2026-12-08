"""Lancement du pont dans un processus CACHÉ (aucune console visible) et lecture de ses lignes JSON."""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

from .. import paths


class BridgeError(RuntimeError):
    def __init__(self, message: str, trace: str = ""):
        super().__init__(message)
        self.trace = trace


class DependencyError(BridgeError):
    """Le Python qui exécute le modèle n'a pas une de ses bibliothèques (numpy, pandas, scikit-learn…)."""

    def __init__(self, module: str, python: str, trace: str = ""):
        super().__init__(f"Le Python qui exécute le modèle ({python}) ne trouve pas « {module} ». Ouvre Paramètres → Modèles de prédiction, "
                         "puis « Détecter » (cherche un Python équipé) ou « Installer les dépendances ».", trace)
        self.module, self.python = module, python


class Cancelled(Exception):
    pass


def _model_venv_python(model_root: str | Path) -> str | None:
    """Environnement virtuel du modèle (`.venv`, `venv`, `env` dans son dossier ou celui du dessus), s'il existe."""
    if not model_root:
        return None
    root = Path(model_root)
    rel = Path("Scripts") / "python.exe" if os.name == "nt" else Path("bin") / "python"
    for base in (root, root.parent):
        for name in (".venv", "venv", "env"):
            p = base / name / rel
            if p.exists():
                return str(p)
    return None


def python_executable(configured: str = "", model_root: str | Path = "") -> str:
    """Interpréteur qui exécute le modèle : celui des réglages ; sinon l'environnement virtuel du modèle ; sinon celui de l'interface
    (python.exe si l'interface tourne sous pythonw.exe)."""
    if configured:
        return configured
    venv = _model_venv_python(model_root)
    if venv:
        return venv
    if getattr(sys, "frozen", False):  # exécutable (PyInstaller) : sys.executable est MMLab.exe, pas un Python. Le modèle exige un Python configuré ou détecté.
        return ""
    exe = Path(sys.executable)
    if os.name == "nt" and exe.name.lower() == "pythonw.exe" and exe.with_name("python.exe").exists():
        return str(exe.with_name("python.exe"))
    return str(exe)


def hidden_process_kwargs() -> dict:
    """Sous Windows : CREATE_NO_WINDOW + fenêtre masquée, pour qu'aucune console ne s'affiche. Sans effet ailleurs."""
    if os.name != "nt":
        return {}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = subprocess.SW_HIDE
    return {"creationflags": subprocess.CREATE_NO_WINDOW, "startupinfo": si}


class BridgeRunner:
    def __init__(self, python: str = "", model_root: str | Path = "", script: Path | None = None):
        self.model_root = str(model_root)
        self.python = python_executable(python, self.model_root)
        self.script = str(script or paths.bridge_script())

    def command_line(self, command: str, args: list[str]) -> list[str]:
        return [self.python, self.script, command, "--model-root", self.model_root, *[str(a) for a in args]]

    def run(self, command: str, args: list[str], on_step: Callable[[str], None] | None = None, on_event: Callable[[dict], None] | None = None,
            tick: Callable[[], None] | None = None, tick_every: float = 1.0, cancel: threading.Event | None = None) -> dict:
        """Exécute une commande du pont et retourne son résultat. `tick` est appelé régulièrement pendant l'exécution (suivi en direct)."""
        if not self.python:
            raise BridgeError("Aucun Python n'est configuré pour exécuter le modèle (le logiciel est installé en exécutable). Ouvre Paramètres → Modèles de prédiction : "
                              "« Détecter », ou « Parcourir » pour choisir un Python 3.12 qui a numpy, pandas, scipy, scikit-learn et joblib.")
        if not self.model_root:
            raise BridgeError("Dossier du modèle introuvable : indique-le dans Paramètres (le dossier qui contient « mmlab »).")
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
        try:
            proc = subprocess.Popen(self.command_line(command, args), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                                    encoding="utf-8", errors="replace", **hidden_process_kwargs())
        except OSError as e:
            raise BridgeError(f"Impossible de lancer Python ({self.python}) : {e}") from e
        lines: queue.Queue = queue.Queue()
        err_tail: deque = deque(maxlen=60)

        def pump_out():
            for line in proc.stdout:  # type: ignore[union-attr]
                lines.put(line)
            lines.put(None)

        def pump_err():
            for line in proc.stderr:  # type: ignore[union-attr]
                err_tail.append(line.rstrip())

        threads = [threading.Thread(target=pump_out, daemon=True), threading.Thread(target=pump_err, daemon=True)]
        for t in threads:
            t.start()
        result, error, last_tick, done = None, None, 0.0, False
        try:
            while not done:
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                try:
                    line = lines.get(timeout=0.25)
                except queue.Empty:
                    line = ""
                if line is None:
                    done = True
                elif line.strip():
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        err_tail.append(line.strip())
                        ev = None
                    if isinstance(ev, dict):
                        kind = ev.get("event")
                        if kind == "result":
                            result = ev.get("data")
                        elif kind == "error":
                            error = ev
                        elif kind == "step" and on_step:
                            on_step(str(ev.get("message", "")))
                        if on_event:
                            on_event(ev)
                if tick and time.time() - last_tick >= tick_every:
                    last_tick = time.time()
                    try:
                        tick()
                    except Exception:  # noqa: BLE001  (le suivi ne doit jamais faire échouer l'exécution)
                        pass
            proc.wait(timeout=30)
        except Cancelled:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise
        finally:
            if proc.poll() is None:
                proc.kill()
            for t in threads:
                t.join(timeout=2)
            for stream in (proc.stdout, proc.stderr):
                try:
                    stream.close()  # type: ignore[union-attr]
                except Exception:  # noqa: BLE001
                    pass
        if error:
            msg, trace = str(error.get("message", "erreur du modèle")), str(error.get("trace", ""))
            missing = re.search(r"No module named '([\w.]+)'", msg + " " + trace)
            if missing:
                raise DependencyError(missing.group(1).split(".")[0], self.python, trace or msg)
            raise BridgeError(msg, trace)
        if result is None:
            tail = "\n".join(err_tail)[-1500:]
            missing = re.search(r"No module named '([\w.]+)'", tail)
            if missing:
                raise DependencyError(missing.group(1).split(".")[0], self.python, tail)
            raise BridgeError(f"Le modèle s'est arrêté sans résultat (code {proc.returncode}).", tail)
        return result
