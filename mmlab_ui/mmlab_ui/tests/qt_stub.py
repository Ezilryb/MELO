"""Faux PySide6 : permet d'exécuter le code de l'interface SANS Qt (aucun dessin, aucun événement).

Ce n'est pas un émulateur : il attrape les erreurs Python de la couche interface (noms inconnus, signaux mal câblés, logique des pages)
mais PAS les erreurs d'utilisation de l'API Qt elle-même. Les signaux sont synchrones ; `QTimer.singleShot` s'exécute immédiatement.
Quelques widgets (champs, listes déroulantes, cases) sont fonctionnels pour que la logique des pages puisse être testée.
"""
from __future__ import annotations

import sys
import types


class _Sig:
    def __init__(self):
        self.slots = []

    def connect(self, f, *a):
        self.slots.append(f)

    def disconnect(self, *a):
        pass

    def emit(self, *args):
        for f in list(self.slots):
            f(*args)


class Signal:
    def __init__(self, *types_):
        self.name = ""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        return obj.__dict__.setdefault("_sigs", {}).setdefault(self.name, _Sig())


def Property(_type, getter=None, setter=None, *a, **k):  # noqa: N802
    return property(getter, setter)


class _Anything:
    """Objet permissif : tout attribut, tout appel et toute opération réussissent et renvoient un objet neutre."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _Anything()

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        sig = _Sig()
        if name in ("clicked", "toggled", "timeout", "textChanged", "textEdited", "returnPressed", "itemClicked", "itemDoubleClicked", "itemSelectionChanged",
                    "currentIndexChanged", "valueChanged", "customContextMenuRequested", "triggered", "accepted", "rejected", "finished", "currentChanged",
                    "stateChanged"):
            return sig
        return _Anything()

    def __bool__(self):
        return False

    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0

    def __int__(self):
        return 0

    def __float__(self):
        return 0.0

    def __index__(self):
        return 0

    def __or__(self, o):
        return self

    __ror__ = __and__ = __rand__ = __or__

    def _num(self, *a):
        return 0

    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __truediv__ = __rtruediv__ = __floordiv__ = _num

    def __lt__(self, o):
        return False

    __le__ = __gt__ = __ge__ = __lt__


class _Meta(type):
    """Les énumérations Qt s'écrivent sur la classe (QPainter.RenderHint.Antialiasing) : tout attribut de classe inconnu est neutre."""

    def __getattr__(cls, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Anything()


class _Base(_Anything, metaclass=_Meta):
    """Base des classes Qt factices (peut être sous-classée par le code de l'interface)."""

    def __init__(self, *a, **k):
        self._text = ""
        self._visible = True

    @staticmethod
    def singleShot(ms, fn):
        fn()

    @classmethod
    def instance(cls):
        return None

    def __bool__(self):
        return True

    def __getattr__(self, name):  # les méthodes inconnues d'un widget renvoient des objets neutres
        return _Anything.__getattr__(self, name)

    # utilitaires réellement fonctionnels
    def setText(self, t):
        self._text = t

    def text(self):
        return self._text

    def setVisible(self, v):
        self._visible = bool(v)

    def show(self):
        self._visible = True

    def hide(self):
        self._visible = False

    def isVisible(self):
        return self._visible

    def isHidden(self):  # noqa: N802
        return not self._visible

    def blockSignals(self, b):
        return False


class _LineEdit(_Base):
    def setPlaceholderText(self, t):
        pass


class _PlainText(_Base):
    def toPlainText(self):
        return self._text

    def setPlainText(self, t):
        self._text = t

    def clear(self):
        self._text = ""


class _Combo(_Base):
    def __init__(self, *a, **k):
        super().__init__()
        self._items, self._idx = [], 0

    def addItem(self, text, data=None):
        self._items.append((text, data))

    def clear(self):
        self._items, self._idx = [], 0

    def findData(self, d):
        for i, (_t, x) in enumerate(self._items):
            if x == d:
                return i
        return -1

    def setCurrentIndex(self, i):
        self._idx = i

    def currentIndex(self):
        return self._idx

    def currentData(self):
        return self._items[self._idx][1] if self._items else None


class _Spin(_Base):
    def __init__(self, *a, **k):
        super().__init__()
        self._v = 0

    def setValue(self, v):
        self._v = v

    def value(self):
        return self._v


class _Check(_Base):
    def __init__(self, *a, **k):
        super().__init__()
        self._c = False

    def setChecked(self, c):
        self._c = bool(c)

    def isChecked(self):
        return self._c


_FUNCTIONAL = {"QLineEdit": _LineEdit, "QPlainTextEdit": _PlainText, "QComboBox": _Combo, "QSpinBox": _Spin, "QCheckBox": _Check}


def _make_module(name: str, extra: dict | None = None) -> types.ModuleType:
    mod = types.ModuleType(name)
    cache: dict = dict(extra or {})

    def __getattr__(attr):  # noqa: N807
        if attr in cache:
            return cache[attr]
        if attr in ("Qt", "QEasingCurve"):
            cache[attr] = _Anything()
        elif attr[:1] == "Q":
            base = _FUNCTIONAL.get(attr, _Base)
            cache[attr] = type(attr, (base,), {})
        else:
            raise AttributeError(attr)
        return cache[attr]

    mod.__getattr__ = __getattr__  # type: ignore[attr-defined]
    return mod


def install() -> None:
    core = _make_module("PySide6.QtCore", {"Signal": Signal, "Property": Property})
    gui = _make_module("PySide6.QtGui")
    widgets = _make_module("PySide6.QtWidgets")
    pkg = types.ModuleType("PySide6")
    pkg.__path__ = []  # type: ignore[attr-defined]
    pkg.QtCore, pkg.QtGui, pkg.QtWidgets = core, gui, widgets  # type: ignore[attr-defined]
    for n, m in (("PySide6", pkg), ("PySide6.QtCore", core), ("PySide6.QtGui", gui), ("PySide6.QtWidgets", widgets)):
        sys.modules[n] = m
