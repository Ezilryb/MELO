"""Cartes affichées dans la zone de chat (réponse du prototype : Réflexion, verdict, relecture Mistral) et réutilisées par la page Entraînement."""
from __future__ import annotations

import html
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPainter
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..core.verdict import STUDY_TEXT
from ..i18n import t
from . import theme
from .fmt import human_duration
from .icons import make_icon
from .widgets import AL, Collapsible, GlowDot, StatusLabel, ThinkingCube, Tile, chart_block

SELECTABLE = Qt.TextInteractionFlag.TextSelectableByMouse
STUDY_LEVEL = {"PROMOTE": "good", "KEEP_CHAMPION": "good", "NO_CHAMPION": "warn", "INSUFFICIENT_EVIDENCE": "warn"}


def _label(text: str, color: str | None = None, size: int = 14, bold: bool = False, wrap: bool = True, selectable: bool = True) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(wrap)
    lab.setStyleSheet(f"color: {color or theme.TEXT}; font-size: {size}px;" + (" font-weight: 600;" if bold else ""))
    if selectable:
        lab.setTextInteractionFlags(SELECTABLE)
    return lab


def _tiles_grid(tiles: list[tuple[str, str, str, str]], columns: int = 3) -> QWidget:
    box = QWidget()
    grid = QGridLayout(box)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(8)
    for i, (label, value, level, hint) in enumerate(tiles):
        grid.addWidget(Tile(label, value, level, hint), i // columns, i % columns)
    for c in range(columns):
        grid.setColumnStretch(c, 1)
    return box


def _open_folder(path: str) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path))))


def _reflection(title: str, steps: list[str], charts: list[dict], expanded: bool) -> Collapsible | None:
    if not steps and not charts:
        return None
    body = QWidget()
    lay = QVBoxLayout(body)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(12)
    if steps:
        lay.addWidget(_label("\n".join(steps), theme.MUTED, 12))
    if charts:
        lay.addWidget(chart_block(charts, columns=2))
    return Collapsible(title, body, expanded=expanded)


class ProbBar(QWidget):
    """Barre de probabilité (180 × 6 px) du verdict."""

    def __init__(self, value: float, color: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._value, self._color = max(0.0, min(1.0, value)), color
        self.setFixedSize(180, 6)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.SOFT))
        p.drawRoundedRect(QRectF(0, 0, self.width(), self.height()), 3, 3)
        p.setBrush(QColor(self._color))
        p.drawRoundedRect(QRectF(0, 0, self.width() * self._value, self.height()), 3, 3)


class UserBubble(QWidget):
    def __init__(self, text: str, csv_name: str | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addStretch(1)
        frame = QFrame()
        frame.setObjectName("UserBubble")
        frame.setMaximumWidth(560)
        v = QVBoxLayout(frame)
        v.setContentsMargins(14, 9, 14, 9)
        v.setSpacing(4)
        if csv_name:
            row = QHBoxLayout()
            ic = QLabel()
            ic.setPixmap(make_icon("file", theme.MUTED, 16).pixmap(16, 16))
            row.addWidget(ic)
            row.addWidget(_label(csv_name, theme.MUTED, 12, wrap=False))
            row.addStretch(1)
            v.addLayout(row)
        if text:
            v.addWidget(_label(text, theme.TEXT, 14))
        lay.addWidget(frame)


class ThinkingBlock(QWidget):
    """Le `.think` du prototype : petit cube 3D qui tourne + étape en cours, en gris. Il se tasse de temps en temps (soupir)."""

    def __init__(self, mode: str = "offline", parent: QWidget | None = None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 4, 0, 4)
        lay.setSpacing(14)
        self.cube = ThinkingCube(32, theme.MODE_COLORS["offline"])
        self.text = _label(t("chat.thinking.0"), theme.MUTED, 14, wrap=False, selectable=False)
        lay.addWidget(self.cube, 0, AL.AlignVCenter)
        lay.addWidget(self.text, 1, AL.AlignVCenter)
        self._step = t("chat.thinking.0")
        self.cube.sigh.connect(self._sigh)

    def _sigh(self) -> None:
        self.text.setText(t("chat.sigh"))
        QTimer.singleShot(1400, lambda: self.text.setText(self._step))

    def add_step(self, text: str) -> None:
        self._step = text
        self.text.setText(text)

    def stop(self) -> None:
        self.cube._timer.stop()


class ResultCard(QWidget):
    """Réponse du modèle, dans l'ordre du prototype : Réflexion (ouverte) · verdict · ligne de relecture Mistral."""

    go_training = Signal(str)

    def __init__(self, result: dict, parent: QWidget | None = None):
        super().__init__(parent)
        v = result.get("verdict") or {}
        review = result.get("review")
        mode = result.get("mode", "offline")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        asset = result.get("asset") or result.get("symbol", "")
        refl = _reflection(f"Réflexion · {result.get('profile', '')} · données {asset}", result.get("steps", []), result.get("charts", []), expanded=True)
        if refl:
            lay.addWidget(refl)

        # -- verdict
        card = QFrame()
        card.setObjectName("Card")
        cl = QHBoxLayout(card)
        cl.setContentsMargins(18, 16, 18, 16)
        cl.setSpacing(22)
        icon_name, color = theme.DIRECTION.get(v.get("direction", "none"), theme.DIRECTION["none"])
        left = QVBoxLayout()
        left.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(8)
        ic = QLabel()
        ic.setPixmap(make_icon(icon_name, color, 28).pixmap(28, 28))
        head.addWidget(ic)
        predicted = v.get("kind") == "prediction"
        head.addWidget(_label(v.get("headline", ""), color if predicted and v.get("direction") in ("up", "down") else theme.TEXT, 28 if predicted else 22, bold=True, wrap=False,
                              selectable=False), 1)
        left.addLayout(head)
        p_up = _first_percent(v)
        if predicted and p_up is not None:
            left.addWidget(ProbBar(p_up, color if v.get("direction") in ("up", "down") else theme.MUTED))
        cl.addLayout(left)
        if predicted and p_up is not None:
            right = QVBoxLayout()
            right.setSpacing(0)
            right.addWidget(_label(f"{p_up * 100:.0f} %".replace(".", ","), theme.TEXT, 24, bold=True, wrap=False, selectable=False))
            right.addWidget(_label("probabilité de hausse · prochaine bougie", theme.MUTED, 12, wrap=False, selectable=False))
            cl.addLayout(right)
        cl.addStretch(1)
        tag = QLabel(_tag_text(mode, review))
        tag.setObjectName("Tag")
        tag.setStyleSheet(f"color: {theme.MUTED}; font-size: 12px; padding: 2px 10px; border: 1px solid {theme.BORDER}; border-radius: 11px;")
        cl.addWidget(tag, 0, AL.AlignTop)
        lay.addWidget(card)

        # -- ligne de relecture (✦ Mistral) ou phrase du modèle (Speed)
        phrase = review["phrase"] if review and review.get("ok") else v.get("phrase", "")
        if review and review.get("ok"):
            row = QHBoxLayout()
            row.setContentsMargins(4, 0, 4, 0)
            row.setSpacing(10)
            sp = QLabel()
            sp.setPixmap(make_icon("sparkle", theme.MUTED, 16).pixmap(16, 16))
            body = QLabel(f"<span style='color:{theme.TEXT}'>Relecture Mistral :</span> {html.escape(phrase)}")
            body.setWordWrap(True)
            body.setTextFormat(Qt.TextFormat.RichText)
            body.setTextInteractionFlags(SELECTABLE)
            body.setStyleSheet(f"color: {theme.MUTED}; font-size: 14px;")
            row.addWidget(sp, 0, AL.AlignTop)
            row.addWidget(body, 1)
            lay.addLayout(row)
            if review.get("error_flag"):
                lay.addWidget(StatusLabel(t("card.review_flag") + "".join(f"\n– {d}" for d in review.get("details", [])), "warn"))
        else:
            line = _label(phrase, theme.MUTED, 14)
            line.setContentsMargins(4, 0, 4, 0)
            lay.addWidget(line)
            if review is not None:
                lay.addWidget(StatusLabel(f"{t('card.review_off')} : {review.get('note', '')}", "info"))
        for e in v.get("errors", []):
            lay.addWidget(StatusLabel(e, "error"))
        for w in v.get("warnings", []):
            lay.addWidget(StatusLabel(w, "warn"))

        actions = QHBoxLayout()
        if v.get("kind") == "no_champion":
            b = QPushButton(t("chat.go_training"))
            b.setProperty("primary", True)
            b.clicked.connect(lambda: self.go_training.emit(result.get("symbol", "")))
            actions.addWidget(b)
        dl = result.get("download")
        if dl and dl.get("path"):
            b2 = QPushButton(t("chat.open_folder"))
            b2.clicked.connect(lambda: _open_folder(str(Path(dl["path"]).parent)))
            actions.addWidget(b2)
        actions.addStretch(1)
        if actions.count() > 1:
            lay.addLayout(actions)
        lay.addWidget(_label(t("card.disclaimer"), theme.MUTED, 12))


def _first_percent(v: dict) -> float | None:
    """Probabilité de hausse (0–1) lue dans les chiffres du verdict (« 71,9 % » dans la phrase du modèle)."""
    for f in v.get("facts", []):
        if isinstance(f, str) and f.endswith(" %"):
            try:
                return float(f[:-2].replace(",", ".")) / 100.0
            except ValueError:
                return None
    return None


def _tag_text(mode: str, review: dict | None) -> str:
    if mode == "speed":
        return "Speed · sans relecture"
    if review and review.get("ok"):
        return "Complet · relu par Mistral"
    return "Complet · relecture indisponible"


class ErrorCard(QFrame):
    def __init__(self, message: str, kind: str = "user", trace: str = "", parent: QWidget | None = None, action: tuple | None = None):
        super().__init__(parent)
        self.setObjectName("Card")
        color = theme.MUTED if kind == "cancel" else theme.BAD
        self.setStyleSheet(f"#Card {{ border-left: 3px solid {color}; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 14)
        lay.setSpacing(8)
        if kind != "cancel":
            lay.addWidget(_label(t("chat.error_title"), theme.TEXT, 14, bold=True))
        lay.addWidget(_label(message, theme.MUTED if kind == "cancel" else theme.TEXT, 14))
        if action:  # (libellé, fonction) : ex. « Ouvrir les paramètres »
            b = QPushButton(action[0])
            b.clicked.connect(lambda: action[1]())
            lay.addWidget(b, 0, AL.AlignLeft)
        if trace.strip():
            body = _label(trace.strip(), theme.MUTED, 11)
            body.setStyleSheet(f"color: {theme.MUTED}; font-size: 11px; font-family: {theme.MONO_FONT};")
            lay.addWidget(Collapsible(t("card.details"), body, expanded=False))


class TrainingResultCard(QFrame):
    """Bilan d'une séance d'entraînement (dans l'historique des chats et sur la page Entraînement)."""

    def __init__(self, result: dict, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Card")
        res, stats = result.get("result") or {}, result.get("stats") or {}
        status = str(res.get("status", ""))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 14)
        lay.setSpacing(10)
        head = QHBoxLayout()
        head.addWidget(GlowDot(theme.MODE_COLORS["training"], 16))
        head.addWidget(_label(f"{result.get('profile', '')} · {result.get('asset', result.get('symbol', ''))}", theme.MUTED, 12, bold=True, wrap=False), 1)
        head.addWidget(_label(t("mode.training"), theme.MUTED, 12, wrap=False))
        lay.addLayout(head)
        level = STUDY_LEVEL.get(status, "neutral")
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        tic = QLabel()
        tic.setPixmap(make_icon("check" if level == "good" else "info", theme.LEVEL_COLORS[level] if level != "neutral" else theme.MUTED, 22).pixmap(22, 22))
        title_row.addWidget(tic)
        title_row.addWidget(_label(STUDY_TEXT.get(status, status).capitalize(), theme.TEXT, 19, bold=True, wrap=False), 1)
        lay.addLayout(title_row)
        if res.get("explanation"):
            lay.addWidget(_label(res["explanation"], theme.TEXT, 13))
        meta = [f"{res.get('n_bars', '?')} chandelles", human_duration(float(result.get("seconds", 0))), f"test final : {result.get('final_bars', '?')} barres",
                "protocole allégé" if result.get("fast") else "protocole complet"]
        lay.addWidget(_label("  ·  ".join(meta), theme.MUTED, 12))
        if stats.get("criteria_total"):
            txt = f"{stats['criteria_passed']} / {stats['criteria_total']} critères du test final satisfaits"
            if stats.get("failed"):
                txt += " — non satisfaits : " + " ; ".join(stats["failed"])
            lay.addWidget(_label(txt, theme.MUTED, 12))
        tiles = [(x["label"], x["value"], x["level"], x.get("hint", "")) for x in stats.get("tiles", [])]
        if tiles:
            lay.addWidget(_tiles_grid(tiles, 2))
        refl = _reflection(t("stats.charts"), [], result.get("charts", []), expanded=False)
        if refl:
            lay.addWidget(refl)
        lay.addWidget(_label(t("card.disclaimer"), theme.MUTED, 11))
