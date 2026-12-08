"""Pont fil d'arrière-plan → fil graphique : les rappels d'une `Job` (exécutée dans un fil Python) deviennent des signaux Qt."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal


class JobBridge(QObject):
    event = Signal(object)  # dict
    done = Signal(object)
    failed = Signal(str, str, str)  # message, kind, trace
