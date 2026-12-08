"""Page « Nouveau chat » / conversation (partie droite de l'écran), d'après le prototype :

• accueil : salutation + ligne grise, puis les trois puces de mode (Complet · Speed · Entraînement) ;
• en bas, toujours : le compositeur arrondi [+ CSV] [texte] [micro] [modèle ⌄] [envoyer] et son indication ;
• conversation : bulle de l'utilisateur à droite, réponse (réflexion, verdict, relecture) à gauche.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QPoint, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (QFileDialog, QFrame, QGraphicsDropShadowEffect, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea,
                               QSizePolicy, QVBoxLayout, QWidget)

from .. import paths
from ..core.jobs import Job
from ..core.profiles import Profile
from ..core.welcome import pick_welcome
from ..i18n import t
from . import theme, voice
from .bridge import JobBridge
from .cards import ErrorCard, ResultCard, ThinkingBlock, TrainingResultCard, UserBubble
from .context import AppContext
from .icons import make_icon
from .widgets import AL, PulseClock, StatusLabel, draw_text, icon_button, paint_glow_dot

MODES = ("offline", "speed")
MARKET_NOTE = {"crypto": "Binance", "equity": "Bourse", "etf": "règles « actions »", "fx": "Devises", "futures": "Contrats à terme"}


class Chip(QPushButton):
    """Puce de mode du prototype : pastille arrondie, point lumineux, contour de la couleur du mode au survol ; anneau de 3 px quand elle est active."""

    def __init__(self, label: str, mode: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._label, self._mode, self._on = label, mode, False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFlat(True)
        self.setStyleSheet("QPushButton { border: none; background: transparent; }")
        fm = QFontMetrics(self.font())
        self.setFixedSize(fm.horizontalAdvance(label) + 14 + 14 + 8 + 12 + 6, 38)
        PulseClock.instance().tick.connect(lambda: self.update() if self.isVisible() else None)

    def set_active(self, on: bool) -> None:
        self._on = on
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        color = QColor(theme.MODE_COLORS[self._mode])
        hot = self.underMouse() or self._on
        r = QRectF(3, 3, self.width() - 6, self.height() - 6)
        if self._on:  # anneau « 0 0 0 3px couleur à 18 % »
            ring = QColor(color)
            ring.setAlphaF(0.18)
            p.setPen(QColor(0, 0, 0, 0))
            p.setBrush(ring)
            p.drawRoundedRect(r.adjusted(-3, -3, 3, 3), r.height() / 2 + 3, r.height() / 2 + 3)
        p.setBrush(QColor(theme.PANEL))
        p.setPen(color if hot else QColor(theme.BORDER))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        paint_glow_dot(p, r.left() + 20, r.center().y(), theme.MODE_COLORS[self._mode], PulseClock.instance().level(2.8, {"offline": 0.0, "speed": 0.33, "training": 0.66}[self._mode]))
        p.setPen(QColor(theme.TEXT if hot else theme.MUTED))
        draw_text(p, QRectF(r.left() + 34, r.top(), r.width() - 40, r.height()), self._label)


class MenuRow(QPushButton):
    """Ligne du menu des modèles : nom à gauche, précision grise à droite."""

    def __init__(self, name: str, note: str, checked: bool, parent: QWidget | None = None):
        super().__init__(parent)
        self._name, self._note, self._checked = name, note, checked
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFlat(True)
        self.setStyleSheet("QPushButton { border: none; background: transparent; }")
        self.setFixedHeight(34)
        self.setMinimumWidth(198)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self.underMouse():
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.SOFT))
            p.drawRoundedRect(QRectF(0, 0, self.width(), self.height()), 8, 8)
        f = QFont(self.font())
        f.setPixelSize(14)
        f.setWeight(QFont.Weight.Medium if self._checked else QFont.Weight.Normal)
        p.setFont(f)
        p.setPen(QColor(theme.TEXT))
        draw_text(p, QRectF(10, 0, self.width() - 20, self.height()), self._name)
        small = QFont(self.font())
        small.setPixelSize(12)
        p.setFont(small)
        p.setPen(QColor(theme.MUTED))
        draw_text(p, QRectF(10, 0, self.width() - 20, self.height()), self._note, AL.AlignRight | AL.AlignVCenter)


class ModelMenu(QWidget):
    """Menu des modèles : s'ouvre au-dessus du bouton, aligné à droite (le `.menu` du prototype)."""

    chosen = Signal(str)

    def __init__(self, profiles: list[Profile], current: str | None, parent: QWidget | None = None):
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 10, 16, 20)
        frame = QFrame()
        frame.setObjectName("Popup")
        shadow = QGraphicsDropShadowEffect(frame)
        shadow.setBlurRadius(32)
        shadow.setOffset(0, 12)
        shadow.setColor(QColor(0, 0, 0, theme.SHADOW_ALPHA))
        frame.setGraphicsEffect(shadow)
        outer.addWidget(frame)
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(0)
        for p in profiles:
            row = MenuRow(p.name, MARKET_NOTE.get(p.market, p.market_label), p.id == current)
            row.clicked.connect(lambda _c=False, pid=p.id: self._pick(pid))
            lay.addWidget(row)

    def _pick(self, pid: str) -> None:
        self.close()
        self.chosen.emit(pid)

    def open_above(self, button: QWidget) -> None:
        self.adjustSize()
        anchor = button.mapToGlobal(QPoint(button.width(), 0))
        self.move(anchor.x() - self.width() + 16, anchor.y() - self.height() + 12)
        self.show()


class ModelButton(QPushButton):
    """« Crypto ⌄ » : le sélecteur de modèle du compositeur."""

    changed = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("ModelBtn")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setIcon(make_icon("chevron_down", theme.MUTED, 14))
        self.setIconSize(QSize(14, 14))
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)  # le chevron passe à droite du texte
        self._profiles: list[Profile] = []
        self._current: str | None = None
        self.clicked.connect(self._open)

    def set_profiles(self, profiles: list[Profile], current_id: str | None) -> None:
        self._profiles = list(profiles)
        self._current = current_id if any(p.id == current_id for p in self._profiles) else (self._profiles[0].id if self._profiles else None)
        self._refresh()

    def profile_id(self) -> str | None:
        return self._current

    def _refresh(self) -> None:
        p = next((x for x in self._profiles if x.id == self._current), None)
        self.setText(p.name if p else "")
        self.setToolTip(t("chat.model") + (f" : {p.name}" if p else ""))

    def _open(self) -> None:
        menu = ModelMenu(self._profiles, self._current, self)
        menu.chosen.connect(self._choose)
        menu.open_above(self)
        self._menu = menu  # garde une référence : sinon le menu est détruit aussitôt

    def _choose(self, pid: str) -> None:
        if pid != self._current:
            self._current = pid
            self._refresh()
            self.changed.emit(pid)


class InputBar(QFrame):
    """Compositeur : [+ CSV] [texte……] [micro] [modèle ⌄] [envoyer] — largeur max 720 px, rayon 18, ombre douce."""

    submitted = Signal(str)
    stop_requested = Signal()
    profile_changed = Signal(str)

    def __init__(self, start_dir_getter, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Composer")
        self._start_dir = start_dir_getter
        self._csv: str | None = None
        self._running = False
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(30)
        shadow.setOffset(0, 8)
        shadow.setColor(QColor(0, 0, 0, int(theme.SHADOW_ALPHA * 0.4)))
        self.setGraphicsEffect(shadow)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 10, 10, 10)
        outer.setSpacing(6)

        self.file_chip = QFrame()
        self.file_chip.setObjectName("FileChip")
        fc = QHBoxLayout(self.file_chip)
        fc.setContentsMargins(8, 3, 3, 3)
        ic = QLabel()
        ic.setPixmap(make_icon("file", theme.MUTED, 16).pixmap(16, 16))
        self.file_label = QLabel("")
        self.file_label.setStyleSheet(f"color: {theme.MUTED}; font-size: 12px;")
        close = icon_button("close", "", 14, theme.MUTED)
        close.clicked.connect(lambda: self.set_csv(None))
        fc.addWidget(ic)
        fc.addWidget(self.file_label)
        fc.addWidget(close)
        self.file_chip.hide()
        outer.addWidget(self.file_chip, 0, AL.AlignLeft)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.plus = icon_button("plus", t("chat.attach"), 18)
        self.plus.setFixedSize(30, 30)
        self.plus.clicked.connect(self.pick_csv)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(t("chat.placeholder"))
        self.edit.setAccessibleName("Marché")
        self.edit.returnPressed.connect(self._on_send)
        self.mic = icon_button("mic", t("chat.mic"), 18)
        self.mic.setFixedSize(30, 30)
        self.mic.clicked.connect(self._on_mic)
        self.picker = ModelButton()
        self.picker.changed.connect(self.profile_changed.emit)
        self.send = QPushButton()
        self.send.setObjectName("SendBtn")
        self.send.setFixedSize(34, 34)
        self.send.setIconSize(QSize(16, 16))
        self.send.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send.clicked.connect(self._on_send_clicked)
        row.addWidget(self.plus)
        row.addWidget(self.edit, 1)
        row.addWidget(self.mic)
        row.addWidget(self.picker)
        row.addWidget(self.send)
        outer.addLayout(row)
        self.set_running(False)

    # -- état ---------------------------------------------------------------------------------------------------------
    def text(self) -> str:
        return self.edit.text().strip()

    def clear(self) -> None:
        self.edit.clear()

    def focus(self) -> None:
        self.edit.setFocus()

    def csv(self) -> str | None:
        return self._csv

    def set_csv(self, path: str | None) -> None:
        self._csv = path
        self.file_chip.setVisible(bool(path))
        self.file_label.setText(Path(path).name if path else "")

    def set_profiles(self, profiles: list[Profile], current_id: str | None) -> None:
        self.picker.set_profiles(profiles, current_id)

    def profile_id(self) -> str | None:
        return self.picker.profile_id()

    def set_running(self, running: bool) -> None:
        self._running = running
        self.send.setIcon(make_icon("stop" if running else "send", theme.PRIMARY_TEXT, 16))
        self.send.setToolTip(t("chat.stop") if running else t("chat.send"))

    # -- actions ------------------------------------------------------------------------------------------------------
    def pick_csv(self) -> None:
        path, _flt = QFileDialog.getOpenFileName(self, t("chat.attach_title"), self._start_dir(), "CSV (*.csv *.txt);;*")
        if path:
            self.set_csv(path)
            self.focus()

    def _on_mic(self) -> None:
        self.focus()
        if not voice.start_system_dictation():
            QMessageBox.information(self, t("chat.mic"), t("chat.voice_unavailable"))

    def _on_send(self) -> None:
        if not self._running:
            self.submitted.emit(self.text())

    def _on_send_clicked(self) -> None:
        if self._running:
            self.stop_requested.emit()
        else:
            self.submitted.emit(self.text())


class ChatPage(QWidget):
    mode_changed = Signal(str)
    chat_changed = Signal(str)  # id du chat courant ("" = aucun) : la barre latérale rafraîchit l'historique
    go_training = Signal(str)
    open_settings = Signal()

    def __init__(self, ctx: AppContext, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Content")
        self.ctx = ctx
        self.chat_id: str | None = None
        self.mode = "offline"
        self.job: Job | None = None
        self._bridge: JobBridge | None = None
        self._running_chat: str | None = None
        self.thinking: ThinkingBlock | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # bandeau si le modèle est introuvable (absent du prototype : n'apparaît que dans ce cas)
        self.banner = QFrame()
        self.banner.setObjectName("Card")
        bl = QHBoxLayout(self.banner)
        bl.setContentsMargins(16, 10, 16, 10)
        bl.addWidget(StatusLabel(t("chat.no_model_root"), "warn", 13), 1)
        pick = QPushButton(t("chat.pick_root"))
        pick.setProperty("primary", True)
        pick.clicked.connect(self._choose_model_root)
        bb = QPushButton(t("chat.open_settings"))
        bb.clicked.connect(self.open_settings.emit)
        bl.addWidget(pick)
        bl.addWidget(bb)
        bw = QHBoxLayout()
        bw.setContentsMargins(18, 0, 18, 6)
        bw.addWidget(self.banner)
        self.banner_wrap = QWidget()
        self.banner_wrap.setLayout(bw)
        lay.addWidget(self.banner_wrap)

        # accueil : salutation, ligne grise, puces
        self.home = QWidget()
        hl = QVBoxLayout(self.home)
        hl.setContentsMargins(24, 24, 24, 24)
        hl.setSpacing(22)
        hl.addStretch(1)
        self.hello = QLabel("")
        self.hello.setWordWrap(True)
        self.hello.setAlignment(AL.AlignCenter)
        self.hello.setMaximumWidth(760)
        self.sub = QLabel("")
        self.sub.setWordWrap(True)
        self.sub.setAlignment(AL.AlignCenter)
        self.sub.setMaximumWidth(760)
        self.sub.setStyleSheet(f"color: {theme.MUTED}; font-size: 14px;")
        title_box = QVBoxLayout()
        title_box.setSpacing(10)
        title_box.addWidget(self.hello, 0, AL.AlignHCenter)
        title_box.addWidget(self.sub, 0, AL.AlignHCenter)
        hl.addLayout(title_box)
        self.chips: dict[str, Chip] = {}
        chips = QHBoxLayout()
        chips.setSpacing(8)
        chips.addStretch(1)
        for key in ("offline", "speed", "training"):
            c = Chip(t("mode." + key), key)
            c.setToolTip(t("mode." + key + ".desc"))
            c.clicked.connect(lambda _c=False, k=key: self._on_chip(k))
            self.chips[key] = c
            chips.addWidget(c)
        chips.addStretch(1)
        hl.addLayout(chips)
        hl.addStretch(1)
        lay.addWidget(self.home, 1)

        # conversation
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        inner = QWidget()
        outer = QHBoxLayout(inner)
        outer.setContentsMargins(16, 12, 16, 20)
        col = QWidget()
        col.setMaximumWidth(760)
        col.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.msg_layout = QVBoxLayout(col)
        self.msg_layout.setContentsMargins(0, 0, 0, 0)
        self.msg_layout.setSpacing(22)
        self.msg_layout.addStretch(1)
        outer.addStretch(1)
        outer.addWidget(col, 100)
        outer.addStretch(1)
        self.scroll.setWidget(inner)
        lay.addWidget(self.scroll, 1)

        # compositeur + indication : toujours en bas
        self.input = InputBar(lambda: str(self.ctx.settings.downloads() if self.ctx.settings.downloads().exists() else Path.home()))
        self.input.setMaximumWidth(720)
        self.input.set_profiles(ctx.book.profiles, ctx.settings.last_profile)
        self.input.submitted.connect(self._submit)
        self.input.stop_requested.connect(self._stop)
        self.input.profile_changed.connect(self._on_profile_changed)
        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        self.hint.setAlignment(AL.AlignCenter)
        self.hint.setMaximumWidth(720)
        self.hint.setStyleSheet(f"color: {theme.MUTED}; font-size: 12px;")
        cw = QVBoxLayout()
        cw.setContentsMargins(16, 0, 16, 22)
        cw.setSpacing(8)
        cw.addWidget(self.input, 0, AL.AlignHCenter)
        cw.addWidget(self.hint, 0, AL.AlignHCenter)
        self.comp_wrap = QWidget()
        self.comp_wrap.setLayout(cw)
        lay.addWidget(self.comp_wrap)

        self.refresh_environment()
        self._update_hint()
        self.new_chat()

    # -- apparence ----------------------------------------------------------------------------------------------------
    def resizeEvent(self, event) -> None:  # noqa: N802
        """Titre d'accueil : `clamp(24px, 3.4vw, 36px)` comme le prototype."""
        size = max(24, min(36, int(self.width() * 0.034)))
        self.hello.setStyleSheet(f"font-size: {size}px; font-weight: 500; color: {theme.TEXT};")
        super().resizeEvent(event)

    def _update_hint(self) -> None:
        p = self.current_profile()
        if p.can_auto_download:
            self.hint.setText("Tape le nom du marché : les données sont téléchargées depuis Binance automatiquement, puis envoyées au modèle choisi.")
        else:
            self.hint.setText(f"Pas de téléchargement automatique pour « {p.market_label} » : joins un fichier CSV avec « + », il sera envoyé au modèle choisi.")

    # -- environnement ------------------------------------------------------------------------------------------------
    def refresh_environment(self) -> None:
        self.banner_wrap.setVisible(self.ctx.settings.resolved_model_root() is None)

    def _choose_model_root(self) -> None:
        d = QFileDialog.getExistingDirectory(self, t("set.model_root"), str(Path.home()))
        if not d:
            return
        root = paths.normalize_model_root(Path(d))
        if root is None:
            QMessageBox.warning(self, t("common.error"), t("chat.not_a_model_root"))
            return
        self.ctx.settings.model_root = str(root)
        self.ctx.save_settings()
        self.refresh_environment()

    def refresh_profiles(self) -> None:
        self.input.set_profiles(self.ctx.book.profiles, self.ctx.settings.last_profile)
        self._update_hint()

    def current_profile(self) -> Profile:
        return self.ctx.book.first(self.input.profile_id())

    def _on_profile_changed(self, pid: str) -> None:
        if pid:
            self.ctx.settings.last_profile = pid
            self.ctx.save_settings()
        self._update_hint()

    # -- état de l'écran ----------------------------------------------------------------------------------------------
    def _set_empty(self, empty: bool) -> None:
        self.home.setVisible(empty)
        self.scroll.setVisible(not empty)

    def _refresh_mode_ui(self) -> None:
        for k, chip in self.chips.items():
            chip.set_active(k == self.mode)

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            return
        self.mode = mode
        self._refresh_mode_ui()
        self.mode_changed.emit(mode)
        if self.chat_id:
            self.ctx.store.update_chat(self.chat_id, mode=mode)
            self.chat_changed.emit(self.chat_id)

    def _on_chip(self, key: str) -> None:
        if key == "training":
            self.go_training.emit("")
        else:
            self.set_mode(key)
            self.input.focus()

    # -- navigation ---------------------------------------------------------------------------------------------------
    def new_chat(self, mode: str | None = None) -> None:
        self._clear_messages()
        self.chat_id = None
        if mode in MODES:
            self.mode = mode
        title, sub = pick_welcome(datetime.now(), self.ctx.settings.display_name())
        self.hello.setText(title)
        self.sub.setText(sub)
        self.sub.setVisible(bool(sub))
        self._set_empty(True)
        self.comp_wrap.setVisible(True)
        self._refresh_mode_ui()
        self.mode_changed.emit(self.mode)
        self.chat_changed.emit("")
        self.input.focus()

    def open_chat(self, chat_id: str) -> None:
        chat = self.ctx.store.get_chat(chat_id)
        if not chat:
            return
        self._clear_messages()
        self.chat_id = chat_id
        is_training = chat["mode"] == "training"
        self.mode = chat["mode"] if chat["mode"] in MODES else self.mode
        self._set_empty(False)
        self.comp_wrap.setVisible(not is_training)
        self._refresh_mode_ui()
        for m in self.ctx.store.messages(chat_id):
            self._append(self._widget_for(m), scroll=False)
        self.mode_changed.emit("training" if is_training else self.mode)
        QTimer.singleShot(60, self._scroll_bottom)

    def _widget_for(self, m: dict) -> QWidget:
        c = m["content"]
        if m["role"] == "user":
            return UserBubble(c.get("text", "") if isinstance(c, dict) else str(c), c.get("csv") if isinstance(c, dict) else None)
        if m["kind"] == "error":
            return ErrorCard(c.get("message", ""), c.get("kind", "user"), c.get("trace", ""), action=self._error_action(c.get("kind", "user")))
        if isinstance(c, dict) and c.get("kind") == "training":
            return TrainingResultCard(c)
        card = ResultCard(c)
        card.go_training.connect(self.go_training.emit)
        return card

    def _error_action(self, kind: str) -> tuple | None:
        return (t("chat.open_settings"), self.open_settings.emit) if kind in ("bridge", "bug") else None

    def _clear_messages(self) -> None:
        if self.thinking:
            self.thinking.stop()
            self.thinking = None
        while self.msg_layout.count() > 1:
            item = self.msg_layout.takeAt(0)
            w = item.widget()
            if w:
                w.setParent(None)
                w.deleteLater()

    def _append(self, w: QWidget, scroll: bool = True) -> None:
        self.msg_layout.insertWidget(self.msg_layout.count() - 1, w)
        if scroll:
            QTimer.singleShot(40, self._scroll_bottom)

    def _scroll_bottom(self) -> None:
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    # -- envoi d'une requête ------------------------------------------------------------------------------------------
    def _submit(self, text: str) -> None:
        csv = self.input.csv()
        text = text.strip()
        if (not text and not csv) or (self.job and self.job.running()):
            return
        profile, mode = self.current_profile(), self.mode
        chat_id = self.ctx.flow.ensure_chat(self.chat_id, mode, profile)
        self.chat_id = self._running_chat = chat_id
        self.ctx.flow.add_user(chat_id, text, csv, profile, mode)
        self._set_empty(False)
        self._append(UserBubble(text, Path(csv).name if csv else None))
        self.input.clear()
        self.input.set_csv(None)
        if self.ctx.settings.resolved_model_root() is None:  # inutile de télécharger quoi que ce soit : on le dit tout de suite
            self.ctx.flow.add_error(chat_id, t("chat.no_model_root"), "user")
            self._append(ErrorCard(t("chat.no_model_root"), "user"))
            self.chat_changed.emit(chat_id)
            return
        self.thinking = ThinkingBlock(mode)
        self._append(self.thinking)
        bridge = JobBridge(self)
        bridge.event.connect(self._on_event)
        bridge.done.connect(lambda r, cid=chat_id: self._on_done(cid, r))
        bridge.failed.connect(lambda msg, kind, trace, cid=chat_id: self._on_failed(cid, msg, kind, trace))
        self._bridge = bridge
        pipe = self.ctx.pipeline
        self.job = Job(lambda emit, cancel: pipe.query(profile, mode, text, csv, emit, cancel), bridge.event.emit, bridge.done.emit, bridge.failed.emit).start()
        self.input.set_running(True)
        self.chat_changed.emit(chat_id)

    def _stop(self) -> None:
        if self.job:
            self.job.cancel()

    def _finish_ui(self, chat_id: str) -> None:
        self.input.set_running(False)
        if self.thinking and self.chat_id == chat_id:
            self.thinking.stop()
            self.thinking.setParent(None)
            self.thinking.deleteLater()
        self.thinking = None

    def _on_event(self, ev: dict) -> None:
        if self.thinking and ev.get("type") == "step":
            self.thinking.add_step(ev.get("text", ""))

    def _on_done(self, chat_id: str, result: dict) -> None:
        self.ctx.flow.add_result(chat_id, result)
        self._finish_ui(chat_id)
        if self.chat_id == chat_id:
            card = ResultCard(result)
            card.go_training.connect(self.go_training.emit)
            self._append(card)
        self.chat_changed.emit(self.chat_id or "")

    def _on_failed(self, chat_id: str, message: str, kind: str, trace: str) -> None:
        self.ctx.flow.add_error(chat_id, message, kind, trace)
        self._finish_ui(chat_id)
        if self.chat_id == chat_id:
            self._append(ErrorCard(message, kind, trace, action=self._error_action(kind)))
        self.chat_changed.emit(self.chat_id or "")
