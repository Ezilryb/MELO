"""Tâches en arrière-plan sans Qt : l'interface les lance, puis reçoit des rappels (à renvoyer vers le fil graphique par des signaux Qt)."""
from __future__ import annotations

import threading
import traceback
from typing import Any, Callable

from .binance import BinanceError
from .pipeline import UserError
from .runner import BridgeError, Cancelled


class Job:
    """`fn(emit, cancel_event)` s'exécute dans un fil ; les rappels sont appelés DEPUIS ce fil.

    on_event(dict) · on_done(résultat) · on_fail(message, kind, trace) avec kind ∈ {"user", "cancel", "bridge", "bug"}.
    """

    def __init__(self, fn: Callable[[Callable[[dict], None], threading.Event], Any], on_event: Callable[[dict], None] | None = None,
                 on_done: Callable[[Any], None] | None = None, on_fail: Callable[[str, str, str], None] | None = None):
        self.fn, self.on_event, self.on_done, self.on_fail = fn, on_event, on_done, on_fail
        self.cancel_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "Job":
        self._thread = threading.Thread(target=self._run, name="mmlab-job", daemon=True)
        self._thread.start()
        return self

    def cancel(self) -> None:
        self.cancel_event.set()

    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def join(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def _emit(self, ev: dict) -> None:
        if self.on_event:
            self.on_event(ev)

    def _fail(self, message: str, kind: str, trace: str = "") -> None:
        if self.on_fail:
            self.on_fail(message, "cancel" if self.cancel_event.is_set() else kind, trace)

    def _run(self) -> None:
        try:
            res = self.fn(self._emit, self.cancel_event)
        except Cancelled:
            self._fail("Opération annulée.", "cancel")
        except UserError as e:
            self._fail(str(e), "user")
        except BinanceError as e:
            self._fail(str(e), "user")
        except BridgeError as e:
            self._fail(str(e), "bridge", e.trace)
        except Exception as e:  # noqa: BLE001
            self._fail(f"{type(e).__name__} : {e}", "bug", traceback.format_exc())
        else:
            if self.on_done:
                self.on_done(res)
