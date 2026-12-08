"""Widgets maison réutilisés par les pages."""
from __future__ import annotations

import math
import random
import time

from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF, QRadialGradient, QTextOption
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from . import theme
from .icons import make_icon

AL = Qt.AlignmentFlag


def draw_text(p: QPainter, rect: QRectF, text: str, align=AL.AlignLeft | AL.AlignVCenter) -> None:
    opt = QTextOption(align)
    opt.setWrapMode(QTextOption.WrapMode.NoWrap)
    p.drawText(rect, text, opt)


def fmt_value(fmt: str, v: float) -> str:
    try:
        return fmt.format(v).replace(".", ",")
    except (ValueError, IndexError, KeyError):
        return str(v)


# ---------------------------------------------------------------------------------------------------------------------
# Horloge de pulsation : un seul minuteur pour tous les points lumineux
# ---------------------------------------------------------------------------------------------------------------------
class PulseClock(QObject):
    tick = Signal()
    _instance: "PulseClock | None" = None

    @classmethod
    def instance(cls) -> "PulseClock":
        if cls._instance is None:
            cls._instance = PulseClock()
        return cls._instance

    def __init__(self) -> None:
        super().__init__()
        self._t0 = time.monotonic()
        self._timer = QTimer(self)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self.tick.emit)
        self._timer.start()

    def level(self, period: float = 2.8, offset: float = 0.0) -> float:
        """Valeur lissée entre 0 et 1 : le point « respire » lentement (une pulsation toutes les 2,8 s, comme le prototype)."""
        phase = ((time.monotonic() - self._t0) / period + offset) % 1.0
        return 0.5 - 0.5 * math.cos(2 * math.pi * phase)


def paint_glow_dot(p: QPainter, cx: float, cy: float, color: str, level: float, radius: float = 4.0) -> None:
    """Point de 8 px qui « pop » lentement : opacité de .55 à 1 et halo qui s'étend (animation `pop` du prototype)."""
    c = QColor(color)
    reach = radius + 2.0 + 6.0 * level
    g = QRadialGradient(QPointF(cx, cy), reach)
    halo = QColor(c)
    halo.setAlphaF(0.55 * level)
    g.setColorAt(0.0, halo)
    g.setColorAt(1.0, QColor(c.red(), c.green(), c.blue(), 0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(g))
    p.drawEllipse(QPointF(cx, cy), reach, reach)
    core = QColor(c)
    core.setAlphaF(0.55 + 0.45 * level)
    p.setBrush(core)
    p.drawEllipse(QPointF(cx, cy), radius, radius)


class GlowDot(QWidget):
    def __init__(self, color: str | None = None, size: int = 16, parent: QWidget | None = None):
        super().__init__(parent)
        self._color, self._offset = color or theme.PRIMARY, random.random()
        self.setFixedSize(size, size)
        PulseClock.instance().tick.connect(self._on_tick)

    def set_color(self, color: str) -> None:
        self._color = color
        self.update()

    def _on_tick(self) -> None:
        if self.isVisible():
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        paint_glow_dot(p, self.width() / 2, self.height() / 2, self._color, PulseClock.instance().level(2.8, self._offset))


# ---------------------------------------------------------------------------------------------------------------------
# Cube de réflexion
# ---------------------------------------------------------------------------------------------------------------------
_FACES = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
_VERTS = [(1.0 if i & 1 else -1.0, 1.0 if i & 2 else -1.0, 1.0 if i & 4 else -1.0) for i in range(8)]
_LIGHT = (-0.4, 0.6, 0.7)


def _rot(v, ax: float, ay: float):
    x, y, z = v
    x1, z1 = x * math.cos(ay) + z * math.sin(ay), -x * math.sin(ay) + z * math.cos(ay)
    y2, z2 = y * math.cos(ax) - z1 * math.sin(ax), y * math.sin(ax) + z1 * math.cos(ax)
    return x1, y2, z2


class ThinkingCube(QWidget):
    """Petite icône de réflexion : un cube filaire qui tourne, respire et, de temps en temps, soupire (il se tasse et émet `sigh`)."""

    sigh = Signal()
    PERIOD = 7.0
    SIGH_AT, SIGH_LEN = 5.4, 1.5

    def __init__(self, size: int = 32, color: str | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self._color = QColor(color or theme.MODE_COLORS["offline"])
        self.setFixedSize(size, size)
        self._t0 = time.monotonic()
        self._t = 0.0
        self._sighing = False
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._advance)
        self._timer.start()  # démarre tout de suite : l'icône tourne dès qu'elle est affichée

    def showEvent(self, event) -> None:  # noqa: N802
        self._timer.start()
        super().showEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)

    def _sigh_progress(self) -> float:
        ph = self._t % self.PERIOD
        return (ph - self.SIGH_AT) / self.SIGH_LEN if self.SIGH_AT <= ph < self.SIGH_AT + self.SIGH_LEN else -1.0

    def _advance(self) -> None:
        self._t = time.monotonic() - self._t0
        s = self._sigh_progress() >= 0
        if s and not self._sighing:
            self.sigh.emit()
        self._sighing = s
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        try:
            self._paint_cube(p)
        except Exception:  # noqa: BLE001  (un défaut de dessin ne doit jamais faire disparaître l'indicateur : repli sur un arc qui tourne)
            self._paint_arc(p)

    def _paint_arc(self, p: QPainter) -> None:
        r = min(self.width(), self.height()) / 2 - 3
        pen = QPen(QColor(theme.ICON), 2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawArc(QRectF(self.width() / 2 - r, self.height() / 2 - r, 2 * r, 2 * r), int(-self._t * 300 * 16) % (360 * 16), 270 * 16)

    def _paint_cube(self, p: QPainter) -> None:
        t, s = self._t, self._sigh_progress()
        sink = math.sin(math.pi * s) if s >= 0 else 0.0
        scale = (1.0 - 0.14 * sink) * (1.0 + 0.03 * math.sin(2 * math.pi * t / 2.4))
        ay = t * 0.9 * (1.0 - 0.75 * sink)
        ax = 0.6 + 0.25 * math.sin(t * 0.7)
        size = min(self.width(), self.height())
        k = size * 0.28 * scale
        cx, cy = self.width() / 2, self.height() / 2 + size * 0.06 * sink
        pts = [_rot(v, ax, ay) for v in _VERTS]
        order = sorted(_FACES, key=lambda f: sum(pts[i][2] for i in f) / 4.0)
        ln = math.sqrt(sum(c * c for c in _LIGHT))
        p.setPen(QPen(QColor(self._color), 1.5))
        for f in order:
            poly = QPolygonF([QPointF(cx + pts[i][0] * k, cy - pts[i][1] * k) for i in f])
            a = [pts[f[1]][j] - pts[f[0]][j] for j in range(3)]
            b = [pts[f[3]][j] - pts[f[0]][j] for j in range(3)]
            n = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
            nl = math.sqrt(sum(x * x for x in n)) or 1.0
            bright = abs(sum(n[j] / nl * _LIGHT[j] / ln for j in range(3)))
            fill = QColor(self._color)
            fill.setAlphaF(0.10 + 0.08 * bright)
            p.setBrush(fill)
            p.drawPolygon(poly)


# ---------------------------------------------------------------------------------------------------------------------
# Éléments simples
# ---------------------------------------------------------------------------------------------------------------------
def icon_button(name: str, tooltip: str = "", size: int = 18, color: str | None = None, object_name: str = "IconBtn") -> QToolButton:
    b = QToolButton()
    b.setObjectName(object_name)
    b.setIcon(make_icon(name, color or theme.ICON, size))
    b.setIconSize(QSize(size, size))
    b.setToolTip(tooltip)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.setAutoRaise(True)
    return b


class Collapsible(QFrame):
    """Équivalent du `<details>` du prototype : carte bordée, résumé en gris avec chevron, contenu en retrait."""

    toggled = Signal(bool)

    def __init__(self, title: str, content: QWidget, expanded: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.button = QPushButton(" " + title)
        self.button.setCheckable(True)
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.button.setIconSize(QSize(14, 14))
        self.button.setStyleSheet(f"QPushButton {{ border: none; background: transparent; text-align: left; padding: 10px 14px; color: {theme.MUTED}; }}"
                                  f"QPushButton:hover {{ background: transparent; color: {theme.TEXT}; }}")
        self.button.toggled.connect(self._on_toggle)
        self.content = content
        holder = QWidget()
        hl = QVBoxLayout(holder)
        hl.setContentsMargins(14, 4, 14, 14)
        hl.addWidget(content)
        self._holder = holder
        lay.addWidget(self.button)
        lay.addWidget(holder)
        self.set_expanded(expanded)

    def _on_toggle(self, on: bool) -> None:
        self._holder.setVisible(on)
        self.button.setIcon(make_icon("chevron_down" if on else "chevron_right", theme.MUTED, 14))
        self.toggled.emit(on)

    def set_expanded(self, on: bool) -> None:
        self.button.setChecked(on)
        self._on_toggle(on)


class Tile(QFrame):
    """Une valeur chiffrée avec son libellé ; une barre de couleur à gauche ET un texte d'aide : jamais la couleur seule."""

    def __init__(self, label: str, value: str, level: str = "neutral", hint: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Tile")
        color = theme.LEVEL_COLORS.get(level, theme.MUTED)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 9)
        lay.setSpacing(1)
        a = QLabel(label)
        a.setStyleSheet(f"color: {theme.MUTED}; font-size: 11px;")
        b = QLabel(value)
        b.setWordWrap(True)
        b.setStyleSheet("font-size: 14px; font-weight: 600;")
        lay.addWidget(a)
        lay.addWidget(b)
        self.value_label = b
        if hint:
            self.setToolTip(hint)
        self.setStyleSheet(f"#Tile {{ border-left: 3px solid {color}; }}")

    def set_value(self, value: str) -> None:
        self.value_label.setText(value)


class StatusLabel(QWidget):
    """Ligne d'état : petite icône monochrome (jamais un emoji) + texte. Types : ok, warn, error, info, none."""

    @staticmethod
    def _kinds() -> dict:
        return {"ok": ("check", theme.GOOD), "warn": ("warning", theme.WARN), "error": ("warning", theme.BAD), "info": ("info", theme.MUTED), "none": (None, theme.MUTED)}

    def __init__(self, text: str = "", kind: str = "none", size: int = 12, parent: QWidget | None = None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(7)
        self._size = size
        self.icon_label = QLabel()
        self.icon_label.setFixedSize(16, 16)
        self.text_label = QLabel()
        self.text_label.setWordWrap(True)
        self.text_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.icon_label, 0, AL.AlignTop)
        lay.addWidget(self.text_label, 1)
        self.set_status(kind, text)

    def setText(self, text: str) -> None:  # noqa: N802  (compatibilité avec QLabel : texte neutre, sans icône)
        self.set_status("none", text)

    def set_status(self, kind: str, text: str) -> None:
        kinds = self._kinds()
        icon, color = kinds.get(kind, kinds["none"])
        if icon:
            self.icon_label.setPixmap(make_icon(icon, color, 16).pixmap(16, 16))
        self.icon_label.setVisible(bool(icon) and bool(text))
        self.text_label.setText(text)
        self.text_label.setStyleSheet(f"color: {color if kind in ('warn', 'error') else theme.MUTED if kind in ('info', 'none') else theme.TEXT}; font-size: {self._size}px;")
        self.setVisible(bool(text))


class Avatar(QWidget):
    def __init__(self, text: str = "U", size: int = 30, parent: QWidget | None = None):
        super().__init__(parent)
        self._text = (text or "U")[:1].upper()
        self.setFixedSize(size, size)

    def set_text(self, text: str) -> None:
        self._text = (text or "U")[:1].upper()
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.PRIMARY))
        p.drawEllipse(QRectF(0.5, 0.5, self.width() - 1, self.height() - 1))
        p.setPen(QColor(theme.PRIMARY_TEXT))
        f = QFont(self.font())
        f.setBold(True)
        p.setFont(f)
        draw_text(p, QRectF(0, 0, self.width(), self.height()), self._text, AL.AlignCenter)


# ---------------------------------------------------------------------------------------------------------------------
# Graphiques
# ---------------------------------------------------------------------------------------------------------------------
class ChartView(QWidget):
    """Dessine un graphique décrit par un dictionnaire (voir `core/extract.py`) : courbes, barres horizontales, courbe de fiabilité."""

    def __init__(self, spec: dict, parent: QWidget | None = None, draw_title: bool = True):
        super().__init__(parent)
        self.spec = spec
        self._draw_title = draw_title
        self._fit_height()
        self.setMinimumWidth(300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        if spec.get("note"):
            self.setToolTip(spec["note"])

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(520, self.height())

    def _fit_height(self) -> None:
        spec, top = self.spec, (24 if self._draw_title else 4)
        kind = spec.get("kind")
        if kind == "bars":
            self.setFixedHeight(top + 20 + 25 * max(1, len(spec.get("values", []))))
        elif kind == "reliability":
            self.setFixedHeight(260)
        elif kind == "candles" or spec.get("axes") is False:
            self.setFixedHeight(96)  # petites courbes du prototype : 90 px
        else:
            self.setFixedHeight(180 if self._draw_title else 160)

    def set_spec(self, spec: dict) -> None:
        """Met à jour les données (suivi en direct d'un entraînement)."""
        self.spec = spec
        self._fit_height()
        self.update()

    # -- dessin -------------------------------------------------------------------------------------------------------
    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        f = QFont(self.font())
        f.setPixelSize(11)
        p.setFont(f)
        if self._draw_title:
            p.setPen(QColor(theme.MUTED))
            draw_text(p, QRectF(2, 0, self.width() - 4, 20), self.spec.get("title", ""))
        kind = self.spec.get("kind")
        if kind == "candles":
            self._candles(p)
        elif kind == "line" and self.spec.get("axes") is False:
            self._sparkline(p)
        elif kind == "line":
            self._line(p)
        elif kind == "bars":
            self._bars(p)
        elif kind == "reliability":
            self._reliability(p)

    def _sparkline(self, p: QPainter) -> None:
        """Courbe nue, sans axes (« Volume relatif », « Confiance du modèle » du prototype)."""
        series = [s for s in self.spec.get("series", []) if s.get("values")]
        if not series:
            return
        vals = [v for s in series for v in s["values"]]
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-12:
            hi = lo + 1.0
        top, W, H = 4.0, float(self.width()), float(self.height()) - 8.0
        for i, s in enumerate(series):
            vs, n = s["values"], len(s["values"])
            path = QPainterPath()
            for j in range(n):
                x, y = W * j / max(n - 1, 1), top + H * (1 - (vs[j] - lo) / (hi - lo))
                path.moveTo(x, y) if j == 0 else path.lineTo(x, y)
            p.setPen(QPen(QColor(theme.CHART_COLORS[i % len(theme.CHART_COLORS)]), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)

    def _candles(self, p: QPainter) -> None:
        """Bougies japonaises (OHLC) : vertes à la hausse, rouges à la baisse."""
        cs = self.spec.get("candles") or []
        if not cs:
            return
        lo, hi = min(c[2] for c in cs), max(c[1] for c in cs)
        if hi - lo < 1e-12:
            hi = lo + 1.0
        top, W, H = 4.0, float(self.width()), float(self.height()) - 8.0
        step = W / len(cs)

        def y(v: float) -> float:
            return top + H * (1 - (v - lo) / (hi - lo))

        for i, (o, h, l, c) in enumerate(cs):
            col = QColor(theme.GOOD if c >= o else theme.BAD)
            x = step * (i + 0.5)
            p.setPen(QPen(col, 1.2))
            p.drawLine(QPointF(x, y(h)), QPointF(x, y(l)))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            body_top, body_h = y(max(o, c)), max(2.0, abs(y(o) - y(c)))
            p.drawRect(QRectF(x - step * 0.3, body_top, step * 0.6, body_h))

    def _line(self, p: QPainter) -> None:
        series = [s for s in self.spec.get("series", []) if s.get("values")]
        if not series:
            return
        left, right, top, bottom = 54.0, 12.0, (26.0 if self._draw_title else 8.0), 30.0
        W, H = self.width() - left - right, self.height() - top - bottom
        vals = [v for s in series for v in s["values"]]
        hline = self.spec.get("hline")
        if hline is not None:
            vals.append(hline)
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-12:
            hi = lo + 1.0
        pad = (hi - lo) * 0.06
        lo, hi = lo - pad, hi + pad
        fmt = self.spec.get("y_fmt", "{:.2f}")
        grid = QPen(QColor(theme.BORDER), 1)
        for i in range(5):
            y = top + H * i / 4
            p.setPen(grid)
            p.drawLine(QPointF(left, y), QPointF(left + W, y))
            p.setPen(QColor(theme.DIM))
            draw_text(p, QRectF(0, y - 8, left - 6, 16), fmt_value(fmt, hi - (hi - lo) * i / 4), AL.AlignRight | AL.AlignVCenter)
        if hline is not None:
            y = top + H * (1 - (hline - lo) / (hi - lo))
            pen = QPen(QColor(theme.DIM), 1, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawLine(QPointF(left, y), QPointF(left + W, y))
        x_legend = left
        for s in series:
            vs = s["values"]
            n = len(vs)
            step = max(1, n // 400)
            path = QPainterPath()
            first = True
            for i in range(0, n, step):
                x = left + W * i / max(n - 1, 1)
                y = top + H * (1 - (vs[i] - lo) / (hi - lo))
                if first:
                    path.moveTo(x, y)
                    first = False
                else:
                    path.lineTo(x, y)
            col = QColor(theme.CHART_COLORS[series.index(s) % len(theme.CHART_COLORS)])
            p.setPen(QPen(col, 1.6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
            p.setPen(col)
            draw_text(p, QRectF(x_legend, self.height() - 22, 160, 18), "— " + s.get("name", ""))
            x_legend += 130

    def _bars(self, p: QPainter) -> None:
        labels, values = self.spec.get("labels", []), self.spec.get("values", [])
        if not values:
            return
        base = self.spec.get("baseline", 0.0)
        fmt = self.spec.get("fmt", "{:.2f}")
        lab_w, right = min(190.0, self.width() * 0.38), 70.0
        x0, W = lab_w + 6, self.width() - lab_w - 6 - right
        lo, hi = min(min(values), base), max(max(values), base)
        if hi - lo < 1e-12:
            hi = lo + 1.0
        zero = x0 + W * (base - lo) / (hi - lo)
        for i, (lab, v) in enumerate(zip(labels, values)):
            y = 28 + i * 25
            p.setPen(QColor(theme.TEXT))
            draw_text(p, QRectF(2, y, lab_w, 20), lab)
            xv = x0 + W * (v - lo) / (hi - lo)
            col = QColor(theme.CHART_COLORS[0] if v >= base else theme.BAD)
            col.setAlphaF(0.85)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(QRectF(min(zero, xv), y + 3, max(abs(xv - zero), 2.0), 14), 3, 3)
            p.setPen(QColor(theme.MUTED))
            draw_text(p, QRectF(max(zero, xv) + 6, y, right, 20), fmt_value(fmt, v))
        p.setPen(QPen(QColor(theme.DIM), 1))
        p.drawLine(QPointF(zero, 24), QPointF(zero, 28 + 25 * len(values) - 4))

    def _reliability(self, p: QPainter) -> None:
        pts = self.spec.get("points", [])
        if not pts:
            return
        top, bottom = (26.0 if self._draw_title else 6.0), 36.0
        side = min(self.width() - 60.0, self.height() - top - bottom)
        x0, y0 = 40.0, top
        lo, hi = -0.08, 1.08

        def sx(v: float) -> float:
            return x0 + side * (v - lo) / (hi - lo)

        def sy(v: float) -> float:
            return y0 + side * (1 - (v - lo) / (hi - lo))

        p.setPen(QPen(QColor(theme.BORDER), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(x0, y0, side, side))
        p.setPen(QPen(QColor(theme.DIM), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(sx(0), sy(0)), QPointF(sx(1), sy(1)))
        for pt in pts:
            col = QColor(theme.CHART_COLORS[0] if pt.get("reliable") else theme.DIM)
            p.setPen(QPen(col, 1.4))
            p.drawLine(QPointF(sx(pt["x"]), sy(max(lo, min(hi, pt["lo"])))), QPointF(sx(pt["x"]), sy(max(lo, min(hi, pt["hi"])))))
            p.setBrush(col if pt.get("reliable") else Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(sx(pt["x"]), sy(pt["y"])), 3.6, 3.6)
        p.setPen(QColor(theme.MUTED))
        draw_text(p, QRectF(x0, y0 + side + 6, side, 16), "probabilité annoncée →", AL.AlignCenter)
        p.save()
        p.translate(14, y0 + side / 2)
        p.rotate(-90)
        draw_text(p, QRectF(-side / 2, -8, side, 16), "fréquence observée →", AL.AlignCenter)
        p.restore()


class ChartCard(QFrame):
    """Carte « gc » du prototype : bordure fine, titre gris de 12 px, graphique dessous."""

    def __init__(self, spec: dict, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("GC")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(4)
        title = QLabel(spec.get("title", ""))
        title.setWordWrap(True)
        title.setStyleSheet(f"color: {theme.MUTED}; font-size: 12px; font-weight: 500;")
        lay.addWidget(title)
        self.chart = ChartView(spec, draw_title=False)
        lay.addWidget(self.chart)


def chart_block(specs: list[dict], parent: QWidget | None = None, columns: int = 2) -> QWidget:
    """Grille de cartes-graphiques (2 colonnes, comme `auto-fit` du prototype dans une conversation de 760 px)."""
    from PySide6.QtWidgets import QGridLayout

    box = QWidget(parent)
    grid = QGridLayout(box)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(14)
    grid.setVerticalSpacing(14)
    for i, spec in enumerate(specs):
        wide = spec.get("kind") == "bars" and len(spec.get("values", [])) > 4
        card = ChartCard(spec)
        if wide and columns > 1:
            grid.addWidget(card, i // columns, 0, 1, columns)
        else:
            grid.addWidget(card, i // columns, i % columns)
    for c in range(columns):
        grid.setColumnStretch(c, 1)
    return box


class Toast(QLabel):
    """Pastille qui apparaît en bas, au centre, puis s'efface (le `toast` du prototype)."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.hide()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

    def show_message(self, text: str, ms: int = 1800) -> None:
        self.setStyleSheet(f"background: {theme.PRIMARY}; color: {theme.PRIMARY_TEXT}; padding: 9px 16px; border-radius: 17px;")
        self.setText(text)
        self.adjustSize()
        parent = self.parentWidget()
        if parent:
            self.move(int((parent.width() - self.width()) / 2), int(parent.height() - self.height() - 22))
        self.show()
        self.raise_()
        self._timer.start(ms)


class LogoMark(QWidget):
    """Carré arrondi de 20 px à dégradé (logo du prototype) : du vert de la palette au corail / terracotta."""

    def __init__(self, size: int = 20, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(size, size)

    def paintEvent(self, _event) -> None:  # noqa: N802
        from PySide6.QtGui import QLinearGradient

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        g = QLinearGradient(0, 0, self.width(), self.height())
        g.setColorAt(0.0, QColor(theme.PRIMARY))
        g.setColorAt(1.0, QColor(theme.ACCENT))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawRoundedRect(QRectF(0, 0, self.width(), self.height()), 6, 6)


def hline() -> QFrame:
    f = QFrame()
    f.setFixedHeight(1)
    f.setStyleSheet(f"background: {theme.BORDER};")
    return f


def h_row(*widgets: QWidget, spacing: int = 8, stretch_last: bool = False) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(spacing)
    for x in widgets:
        lay.addWidget(x)
    if stretch_last:
        lay.addStretch(1)
    return w
