"""Icônes dessinées à la main (aucun fichier image) : trait fin, monochromes, nettes à toute taille."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from . import theme

_CACHE: dict[tuple, QIcon] = {}


def _poly(p: QPainter, pts: list[tuple[float, float]], closed: bool = False) -> None:
    path = QPainterPath(QPointF(*pts[0]))
    for x, y in pts[1:]:
        path.lineTo(x, y)
    if closed:
        path.closeSubpath()
    p.drawPath(path)


def _draw(name: str, p: QPainter, color: QColor) -> None:
    if name == "sidebar":
        p.drawRoundedRect(QRectF(3.5, 5, 17, 14), 2.5, 2.5)
        p.drawLine(QPointF(9.5, 5), QPointF(9.5, 19))
    elif name == "plus":
        p.drawLine(QPointF(12, 5.5), QPointF(12, 18.5))
        p.drawLine(QPointF(5.5, 12), QPointF(18.5, 12))
    elif name == "offline":  # mode complet : pile de couches
        _poly(p, [(12, 4.5), (20.5, 9), (12, 13.5), (3.5, 9)], closed=True)
        _poly(p, [(3.5, 12.8), (12, 17.3), (20.5, 12.8)])
        _poly(p, [(3.5, 16.6), (12, 21.1), (20.5, 16.6)])
    elif name == "speed":  # éclair en contour
        _poly(p, [(13.2, 3), (5.8, 13.2), (11.2, 13.2), (10.3, 21), (18.2, 10.5), (12.9, 10.5)], closed=True)
    elif name == "training":  # courbe qui monte
        _poly(p, [(4, 19.5), (4, 4.5)])
        _poly(p, [(4, 19.5), (20.5, 19.5)])
        _poly(p, [(7, 15.5), (11, 11), (14, 13.8), (19.5, 7)])
    elif name == "settings":
        p.drawEllipse(QRectF(8.6, 8.6, 6.8, 6.8))
        for k in range(8):
            a = k * math.pi / 4
            p.drawLine(QPointF(12 + 6.6 * math.cos(a), 12 + 6.6 * math.sin(a)), QPointF(12 + 8.8 * math.cos(a), 12 + 8.8 * math.sin(a)))
        p.drawEllipse(QRectF(5.6, 5.6, 12.8, 12.8))
    elif name == "mic":
        p.drawRoundedRect(QRectF(9.2, 3.5, 5.6, 10.3), 2.8, 2.8)
        path = QPainterPath(QPointF(6, 11.3))
        path.arcTo(QRectF(6, 6.3, 12, 10.4), 180, 180)
        p.drawPath(path)
        p.drawLine(QPointF(12, 16.8), QPointF(12, 20))
        p.drawLine(QPointF(8.8, 20), QPointF(15.2, 20))
    elif name == "send":
        p.drawLine(QPointF(12, 18.5), QPointF(12, 6))
        _poly(p, [(6.5, 11.2), (12, 5.7), (17.5, 11.2)])
    elif name == "stop":
        p.setBrush(color)
        p.drawRoundedRect(QRectF(7, 7, 10, 10), 2, 2)
    elif name == "chevron_down":
        _poly(p, [(7, 9.8), (12, 14.8), (17, 9.8)])
    elif name == "chevron_right":
        _poly(p, [(9.8, 7), (14.8, 12), (9.8, 17)])
    elif name == "close":
        p.drawLine(QPointF(7, 7), QPointF(17, 17))
        p.drawLine(QPointF(17, 7), QPointF(7, 17))
    elif name == "file":
        _poly(p, [(6.5, 3.5), (13.5, 3.5), (17.5, 7.5), (17.5, 20.5), (6.5, 20.5)], closed=True)
        _poly(p, [(13.5, 3.5), (13.5, 7.5), (17.5, 7.5)])
    elif name == "folder":
        _poly(p, [(3.5, 6.5), (9.5, 6.5), (11.5, 8.5), (20.5, 8.5), (20.5, 19.5), (3.5, 19.5)], closed=True)
    elif name == "model":  # cube
        _poly(p, [(12, 3.5), (19.5, 7.7), (19.5, 16.3), (12, 20.5), (4.5, 16.3), (4.5, 7.7)], closed=True)
        _poly(p, [(4.5, 7.7), (12, 12), (19.5, 7.7)])
        p.drawLine(QPointF(12, 12), QPointF(12, 20.5))
    elif name == "check":
        _poly(p, [(5.5, 12.5), (10, 17), (18.5, 7.5)])
    elif name == "warning":  # triangle + point d'exclamation
        _poly(p, [(12, 4), (21, 19.5), (3, 19.5)], closed=True)
        p.drawLine(QPointF(12, 10), QPointF(12, 14.2))
        p.drawPoint(QPointF(12, 16.9))
    elif name == "info":
        p.drawEllipse(QRectF(4, 4, 16, 16))
        p.drawLine(QPointF(12, 11), QPointF(12, 16.3))
        p.drawPoint(QPointF(12, 8.1))
    elif name == "trend_up":  # ↗
        p.drawLine(QPointF(7, 17), QPointF(17, 7))
        _poly(p, [(9.5, 7), (17, 7), (17, 14.5)])
    elif name == "trend_down":  # ↘
        p.drawLine(QPointF(7, 7), QPointF(17, 17))
        _poly(p, [(17, 9.5), (17, 17), (9.5, 17)])
    elif name == "sparkle":  # ✦ relecture Mistral
        path = QPainterPath(QPointF(12, 3.5))
        path.quadTo(12.8, 11.2, 20.5, 12)
        path.quadTo(12.8, 12.8, 12, 20.5)
        path.quadTo(11.2, 12.8, 3.5, 12)
        path.quadTo(11.2, 11.2, 12, 3.5)
        p.drawPath(path)
    elif name == "arrow_up":
        p.drawLine(QPointF(12, 19), QPointF(12, 5.5))
        _poly(p, [(6.5, 11), (12, 5.5), (17.5, 11)])
    elif name == "arrow_down":
        p.drawLine(QPointF(12, 5), QPointF(12, 18.5))
        _poly(p, [(6.5, 13), (12, 18.5), (17.5, 13)])
    elif name == "minus":
        p.drawLine(QPointF(6, 12), QPointF(18, 12))
    elif name == "dot":
        p.setBrush(color)
        p.drawEllipse(QRectF(8, 8, 8, 8))
    elif name == "circle":
        p.drawEllipse(QRectF(7.5, 7.5, 9, 9))


def make_icon(name: str, color: str | None = None, size: int = 20) -> QIcon:
    color = color or theme.ICON
    key = (name, color, size)
    if key in _CACHE:
        return _CACHE[key]
    scale = 2  # rendu à double résolution : net sur écrans haute densité
    pm = QPixmap(size * scale, size * scale)
    pm.fill(Qt.GlobalColor.transparent)
    pm.setDevicePixelRatio(scale)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.scale(size / 24.0, size / 24.0)
    c = QColor(color)
    pen = QPen(c, 1.6)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    _draw(name, p, c)
    p.end()
    icon = QIcon(pm)
    _CACHE[key] = icon
    return icon
