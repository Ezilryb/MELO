"""Barre latérale gauche (prototype « MMLab ») :

1. haut : logo + nom, bouton pour replier ;
2. navigation : Nouveau chat, puis Complet · Speed · Entraînement (point lumineux de la couleur du mode) ;
3. historique des chats (point + titre + nom du modèle ; clic droit = fiche) ;
4. pied : utilisateur et Paramètres.

Repliée, elle disparaît complètement (largeur 0, masquée) : plus aucun onglet n'est visible ni sélectionnable. Le bouton qui la rouvre
est dans la barre du haut de la fenêtre.
"""
from __future__ import annotations

from PySide6.QtCore import Property, QEasingCurve, QPoint, QPropertyAnimation, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (QFrame, QGraphicsDropShadowEffect, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QSizePolicy, QStyle, QStyledItemDelegate, QVBoxLayout, QWidget)

from ..i18n import t
from . import theme
from .fmt import to_local
from .icons import make_icon
from .widgets import AL, LogoMark, PulseClock, draw_text, hline, icon_button, paint_glow_dot

EXPANDED_W = 268
MODE_KEYS = {"offline": "mode.offline", "speed": "mode.speed", "training": "mode.training"}


class NavRow(QPushButton):
    """Ligne de navigation dessinée à la main : fond doux au survol / actif, puis point lumineux, icône ou avatar, puis texte."""

    def __init__(self, label: str, kind: str = "dot", mode: str | None = None, icon: str | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self._label, self._kind, self._mode, self._icon = label, kind, mode, icon
        self._active = False
        self._avatar = "U"
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(38)
        self.setToolTip(label)
        self.setFlat(True)
        self.setStyleSheet("QPushButton { border: none; background: transparent; }")
        PulseClock.instance().tick.connect(self._on_tick)

    def set_label(self, text: str) -> None:
        self._label = text
        self.setToolTip(text)
        self.update()

    def set_avatar(self, text: str) -> None:
        self._avatar = (text or "U")[:1].upper()
        self.update()

    def set_active(self, on: bool) -> None:
        self._active = on
        self.update()

    def _on_tick(self) -> None:
        if self._kind == "dot" and self.isVisible():
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(0, 0, self.width(), self.height())
        hot = self.underMouse() or self._active
        if hot:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.SOFT))
            p.drawRoundedRect(r, 9, 9)
        strong = self._kind in ("new",) or hot
        cy = r.center().y()
        if self._kind == "dot" and self._mode:
            paint_glow_dot(p, 18, cy, theme.MODE_COLORS[self._mode], PulseClock.instance().level(2.8, {"offline": 0.0, "speed": 0.33, "training": 0.66}.get(self._mode, 0.0)))
        elif self._kind == "avatar":
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.PRIMARY))
            p.drawEllipse(QRectF(10, cy - 13, 26, 26))
            f = QFont(self.font())
            f.setPixelSize(12)
            f.setWeight(QFont.Weight.DemiBold)
            p.setFont(f)
            p.setPen(QColor(theme.PRIMARY_TEXT))
            draw_text(p, QRectF(10, cy - 13, 26, 26), self._avatar, AL.AlignCenter)
        elif self._icon:
            make_icon(self._icon, theme.TEXT if strong else theme.MUTED, 18).paint(p, QRect(9, int(cy) - 9, 18, 18))
        f = QFont(self.font())
        f.setPixelSize(14)
        f.setWeight(QFont.Weight.Medium if self._kind == "new" else QFont.Weight.Normal)
        p.setFont(f)
        p.setPen(QColor(theme.TEXT if strong else theme.MUTED))
        draw_text(p, QRectF(38, 0, self.width() - 46, self.height()), QFontMetrics(f).elidedText(self._label, Qt.TextElideMode.ElideRight, max(10, self.width() - 46)))


class HistoryDelegate(QStyledItemDelegate):
    """Ligne d'historique : point de la couleur du mode, titre, puis nom du modèle en petit à droite."""

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        return QSize(option.rect.width(), 36)

    def paint(self, painter: QPainter, option, index) -> None:
        chat = index.data(Qt.ItemDataRole.UserRole) or {}
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(option.rect).adjusted(0, 1, 0, -1)
        if option.state & QStyle.StateFlag.State_Selected or option.state & QStyle.StateFlag.State_MouseOver:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme.SOFT))
            painter.drawRoundedRect(r, 9, 9)
        try:
            offset = (int(str(chat.get("id", "0"))[:6], 16) % 100) / 100.0
        except ValueError:
            offset = 0.0
        paint_glow_dot(painter, r.left() + 18, r.center().y(), theme.MODE_COLORS.get(chat.get("mode", "offline"), theme.PRIMARY), PulseClock.instance().level(2.8, offset))
        small = QFont(painter.font())
        small.setPixelSize(11)
        fm_small = QFontMetrics(small)
        model = str(chat.get("profile_name") or "")
        model_w = min(90, fm_small.horizontalAdvance(model)) if model else 0
        f = QFont(painter.font())
        f.setPixelSize(14)
        painter.setFont(f)
        title_w = int(r.width() - 38 - model_w - (14 if model else 8))
        painter.setPen(QColor(theme.TEXT))
        draw_text(painter, QRectF(r.left() + 38, r.top(), title_w, r.height()), QFontMetrics(f).elidedText(str(chat.get("title", "")), Qt.TextElideMode.ElideRight, max(10, title_w)))
        if model:
            painter.setFont(small)
            painter.setPen(QColor(theme.MUTED))
            draw_text(painter, QRectF(r.right() - model_w - 8, r.top(), model_w, r.height()), fm_small.elidedText(model, Qt.TextElideMode.ElideRight, model_w), AL.AlignRight | AL.AlignVCenter)
        painter.restore()


class InfoPopup(QWidget):
    """Fiche d'un chat (clic droit) : le `.ctx` du prototype — Date, Mode, Modèle, Marché — avec Renommer / Supprimer."""

    rename = Signal(str)
    delete = Signal(str)

    def __init__(self, chat: dict, parent: QWidget | None = None):
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.chat = chat
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 10, 14, 18)
        self.frame = QFrame()
        self.frame.setObjectName("Popup")
        self.frame.setMinimumWidth(240)
        shadow = QGraphicsDropShadowEffect(self.frame)
        shadow.setBlurRadius(32)
        shadow.setOffset(0, 12)
        shadow.setColor(QColor(0, 0, 0, theme.SHADOW_ALPHA))
        self.frame.setGraphicsEffect(shadow)
        outer.addWidget(self.frame)
        lay = QVBoxLayout(self.frame)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(5)
        local = to_local(chat.get("created_at", ""))
        market = chat.get("symbol") or chat.get("market") or "—"
        rows = [("Date", local.strftime("%d/%m/%Y à %H:%M")), (t("hist.mode"), t(MODE_KEYS.get(chat.get("mode", ""), "mode.offline"))), (t("hist.model"), chat.get("profile_name") or "—"),
                (t("hist.market"), market)]
        if chat.get("status"):
            rows.append((t("hist.status"), str(chat["status"])))
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(4)
        for i, (k, v) in enumerate(rows):
            a, b = QLabel(k), QLabel(v)
            a.setStyleSheet(f"color: {theme.MUTED}; font-size: 13px;")
            b.setStyleSheet("font-weight: 500; font-size: 13px;")
            b.setWordWrap(True)
            b.setMaximumWidth(210)
            grid.addWidget(a, i, 0, AL.AlignTop)
            grid.addWidget(b, i, 1, AL.AlignRight)
        lay.addLayout(grid)
        lay.addSpacing(4)
        lay.addWidget(hline())
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 4, 0, 0)
        rn, dl = QPushButton(t("hist.rename")), QPushButton(t("hist.delete"))
        for b in (rn, dl):
            b.setFlat(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
        rn.setStyleSheet(f"QPushButton {{ border: none; background: transparent; color: {theme.MUTED}; padding: 4px 6px; }} QPushButton:hover {{ color: {theme.TEXT}; }}")
        dl.setStyleSheet(f"QPushButton {{ border: none; background: transparent; color: {theme.BAD}; padding: 4px 6px; }} QPushButton:hover {{ text-decoration: underline; }}")
        rn.clicked.connect(self._on_rename)
        dl.clicked.connect(self._on_delete)
        buttons.addWidget(rn)
        buttons.addStretch(1)
        buttons.addWidget(dl)
        lay.addLayout(buttons)

    def _on_rename(self) -> None:
        self.close()
        self.rename.emit(self.chat["id"])

    def _on_delete(self) -> None:
        self.close()
        self.delete.emit(self.chat["id"])

    def open_at(self, pos: QPoint) -> None:
        self.adjustSize()
        self.move(pos)
        self.show()


class Sidebar(QFrame):
    new_chat = Signal()
    open_mode = Signal(str)  # "offline" | "speed"
    open_training = Signal()
    open_chat = Signal(str)
    open_settings = Signal()
    rename_chat = Signal(str, str)
    delete_chat = Signal(str)
    collapsed_changed = Signal(bool)

    def __init__(self, collapsed: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self._collapsed = collapsed
        self._chats: dict[str, dict] = {}
        self._anim: QPropertyAnimation | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 14, 10, 10)
        root.setSpacing(2)

        # 1. haut : logo + nom + bouton replier
        top = QHBoxLayout()
        top.setContentsMargins(6, 0, 0, 0)
        top.setSpacing(9)
        self.logo = LogoMark(20)
        self.name = QLabel(t("app.name"))
        self.name.setStyleSheet("font-size: 17px; font-weight: 600;")
        self.toggle = icon_button("sidebar", t("nav.collapse"), 18)
        top.addWidget(self.logo)
        top.addWidget(self.name)
        top.addStretch(1)
        top.addWidget(self.toggle)
        root.addLayout(top)
        root.addSpacing(14)

        # 2. navigation
        self.btn_new = NavRow(t("nav.new_chat"), "new", icon="plus")
        self.btn_offline = NavRow(t("nav.offline"), "dot", mode="offline")
        self.btn_speed = NavRow(t("nav.speed"), "dot", mode="speed")
        self.btn_train = NavRow(t("nav.training"), "dot", mode="training")
        self.nav = {"new": self.btn_new, "offline": self.btn_offline, "speed": self.btn_speed, "training": self.btn_train}
        for b in self.nav.values():
            root.addWidget(b)
        root.addSpacing(16)

        # 3. historique
        self.history_label = QLabel(t("nav.history"))
        self.history_label.setStyleSheet(f"color: {theme.MUTED}; font-size: 12px; font-weight: 500; padding: 0 10px 6px 10px;")
        root.addWidget(self.history_label)
        self.empty_label = QLabel(t("nav.history_empty"))
        self.empty_label.setStyleSheet(f"color: {theme.MUTED}; font-size: 13px; padding: 4px 10px;")
        root.addWidget(self.empty_label)
        self.history = QListWidget()
        self.history.setObjectName("History")
        self.history.setFrameShape(QFrame.Shape.NoFrame)
        self.history.setMouseTracking(True)
        self.history.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.history.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.history.setItemDelegate(HistoryDelegate(self.history))
        self.history.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        root.addWidget(self.history, 1)

        # 4. pied : utilisateur + paramètres
        self.foot_line = hline()
        root.addWidget(self.foot_line)
        root.addSpacing(6)
        self.user_btn = NavRow("", "avatar")
        self.btn_settings = NavRow(t("nav.settings"), "icon", icon="settings")
        root.addWidget(self.user_btn)
        root.addWidget(self.btn_settings)

        self.toggle.clicked.connect(lambda: self.set_collapsed(True))
        self.btn_new.clicked.connect(self.new_chat.emit)
        self.btn_offline.clicked.connect(lambda: self.open_mode.emit("offline"))
        self.btn_speed.clicked.connect(lambda: self.open_mode.emit("speed"))
        self.btn_train.clicked.connect(self.open_training.emit)
        self.btn_settings.clicked.connect(self.open_settings.emit)
        self.user_btn.clicked.connect(self.open_settings.emit)
        self.history.itemClicked.connect(self._on_item)
        self.history.customContextMenuRequested.connect(self._on_context)
        PulseClock.instance().tick.connect(self._on_pulse)
        self.set_collapsed(collapsed, animate=False)

    # -- largeur animée -----------------------------------------------------------------------------------------------
    def _get_w(self) -> int:
        return self.width()

    def _set_w(self, w: int) -> None:
        self.setFixedWidth(int(w))

    sidebarWidth = Property(int, _get_w, _set_w)

    def is_collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool, animate: bool = True) -> None:
        """Repliée = invisible et inerte (largeur 0). La rouvrir se fait depuis la barre du haut de la fenêtre."""
        self._collapsed = collapsed
        self.empty_label.setVisible(not self._chats)
        target = 0 if collapsed else EXPANDED_W
        if self._anim is not None:
            self._anim.stop()
        if animate and self.isVisible():
            self.setVisible(True)
            self._anim = QPropertyAnimation(self, b"sidebarWidth", self)
            self._anim.setDuration(190)
            self._anim.setStartValue(self.width())
            self._anim.setEndValue(target)
            self._anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
            self._anim.finished.connect(lambda: self.setVisible(not self._collapsed))
            self._anim.start()
        else:
            self.setFixedWidth(target)
            self.setVisible(not collapsed)
        self.collapsed_changed.emit(collapsed)

    # -- contenu ------------------------------------------------------------------------------------------------------
    def set_active(self, key: str) -> None:
        for k, b in self.nav.items():
            b.set_active(k == key)

    def set_user(self, name: str) -> None:
        self.user_btn.set_label(name)
        self.user_btn.set_avatar(name)

    def refresh(self, chats: list[dict], selected_id: str | None = None) -> None:
        self._chats = {c["id"]: c for c in chats}
        self.history.clear()
        for c in chats:
            it = QListWidgetItem(c.get("title", ""))
            it.setData(Qt.ItemDataRole.UserRole, c)
            self.history.addItem(it)
            if c["id"] == selected_id:
                self.history.setCurrentItem(it)
        self.empty_label.setVisible(not chats)

    def _on_pulse(self) -> None:
        if self.isVisible() and self.history.count():
            self.history.viewport().update()

    def _on_item(self, item: QListWidgetItem) -> None:
        chat = item.data(Qt.ItemDataRole.UserRole)
        if chat:
            self.open_chat.emit(chat["id"])

    def _on_context(self, pos) -> None:
        item = self.history.itemAt(pos)
        if not item:
            return
        chat = item.data(Qt.ItemDataRole.UserRole)
        pop = InfoPopup(chat, self)
        pop.rename.connect(self._ask_rename)
        pop.delete.connect(self._ask_delete)
        pop.open_at(QCursor.pos())
        self._popup = pop  # garde une référence : sinon le popup est détruit aussitôt

    def _ask_rename(self, chat_id: str) -> None:
        old = self._chats.get(chat_id, {}).get("title", "")
        text, ok = QInputDialog.getText(self, t("hist.rename_title"), t("hist.rename_label"), text=old)
        if ok and text.strip():
            self.rename_chat.emit(chat_id, text.strip())

    def _ask_delete(self, chat_id: str) -> None:
        r = QMessageBox.question(self, t("hist.delete"), t("hist.delete_confirm"))
        if r == QMessageBox.StandardButton.Yes:
            self.delete_chat.emit(chat_id)
