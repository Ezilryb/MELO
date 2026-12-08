"""Fenêtre principale : barre latérale repliable à gauche ; à droite, barre du haut (fil d'Ariane + état du modèle) puis les pages."""
from __future__ import annotations

from PySide6.QtCore import QSize, QTimer, Qt
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QMainWindow, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from ..core import pythons
from ..core.jobs import Job
from ..core.runner import BridgeError, BridgeRunner, python_executable
from ..i18n import t
from . import theme
from .bridge import JobBridge
from .chat_page import ChatPage
from .context import AppContext
from .icons import make_icon
from .settings_page import SettingsPage
from .sidebar import Sidebar
from .training_page import TrainingPage
from .widgets import GlowDot, Toast, icon_button

AL = Qt.AlignmentFlag
PAGES = ("chat", "training", "settings")


class TopBar(QWidget):
    """Barre du haut du prototype : [bouton « déplier »] · fil d'Ariane (point + mode) · pastille d'état du modèle à droite."""


    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(18, 12, 18, 6)
        lay.setSpacing(10)
        self.open_btn = icon_button("sidebar", t("nav.expand"), 18)
        self.open_btn.hide()
        self.dot = GlowDot(theme.PRIMARY, 16)
        self.crumb = QLabel("")
        self.crumb.setStyleSheet("font-size: 14px; font-weight: 500;")
        self.pill = QPushButton()
        self.pill.setObjectName("TopPill")
        self.pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pill.setIconSize(QSize(14, 14))
        lay.addWidget(self.open_btn)
        lay.addWidget(self.dot)
        lay.addWidget(self.crumb)
        lay.addStretch(1)
        lay.addWidget(self.pill)

    def set_crumb(self, text: str, mode: str | None) -> None:
        self.crumb.setText(text)
        self.dot.setVisible(bool(mode))
        if mode:
            self.dot.set_color(theme.MODE_COLORS.get(mode, theme.PRIMARY))

    def set_status(self, kind: str, text: str, tooltip: str = "") -> None:
        color = {"ready": theme.GOOD, "busy": theme.WARN, "checking": theme.MUTED, "missing": theme.BAD, "broken": theme.BAD}.get(kind, theme.MUTED)
        self.pill.setIcon(make_icon("dot", color, 14))
        self.pill.setText(" " + text)
        self.pill.setToolTip(tooltip)

    def set_sidebar_collapsed(self, collapsed: bool) -> None:
        self.open_btn.setVisible(collapsed)


class MainWindow(QMainWindow):
    def __init__(self, ctx: AppContext, start_page: str = "chat", start_chat: str | None = None):
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle(t("app.name"))
        self.resize(1280, 820)
        self.setMinimumSize(900, 600)

        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.sidebar = Sidebar(ctx.settings.sidebar_collapsed)
        right = QWidget()
        right.setObjectName("Content")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        self.topbar = TopBar()
        self.stack = QStackedWidget()
        self.chat = ChatPage(ctx)
        self.training = TrainingPage(ctx)
        self.settings_page = SettingsPage(ctx)
        for page in (self.chat, self.training, self.settings_page):
            self.stack.addWidget(page)
        rl.addWidget(self.topbar)
        rl.addWidget(self.stack, 1)
        lay.addWidget(self.sidebar)
        lay.addWidget(right, 1)
        self.setCentralWidget(central)
        self.toast_label = Toast(central)

        s = self.sidebar
        s.new_chat.connect(lambda: self.show_chat(new=True))
        s.open_mode.connect(lambda m: self.show_chat(new=True, mode=m))
        s.open_training.connect(self.show_training)
        s.open_chat.connect(self.open_chat)
        s.open_settings.connect(self.show_settings)
        s.rename_chat.connect(self._rename_chat)
        s.delete_chat.connect(self._delete_chat)
        s.collapsed_changed.connect(self._on_collapsed)
        self.topbar.open_btn.clicked.connect(lambda: self.sidebar.set_collapsed(False))
        self.chat.chat_changed.connect(lambda cid: self.refresh_history(cid or None))
        self.chat.mode_changed.connect(self._on_chat_mode)
        self.chat.go_training.connect(self.show_training)
        self.chat.open_settings.connect(self.show_settings)
        self.training.chat_changed.connect(lambda _cid: self.refresh_history())
        self.settings_page.settings_changed.connect(self._on_settings_changed)
        self.settings_page.data_changed.connect(self._on_data_changed)
        self.settings_page.toast.connect(self.toast)
        self.settings_page.model_check_requested.connect(self.check_model)
        self.topbar.pill.clicked.connect(self._on_pill)
        self._model_state: tuple[str, str] = ("checking", "")
        self._model_bridge: JobBridge | None = None
        self._model_job: Job | None = None

        self.topbar.set_sidebar_collapsed(self.sidebar.is_collapsed())
        s.set_user(ctx.settings.display_name())
        self.refresh_history()
        self._status_timer = QTimer(self)
        self._status_timer.setInterval(1000)
        self._status_timer.timeout.connect(self.update_status)
        self._status_timer.start()
        if start_page == "settings":
            self.show_settings()
        elif start_page == "training":
            self.show_training()
        elif start_chat:
            self.open_chat(start_chat)
        else:
            self.show_chat(new=True)
        self.update_status()
        QTimer.singleShot(250, self.check_model)

    # -- messages et état ---------------------------------------------------------------------------------------------
    def toast(self, text: str) -> None:
        self.toast_label.show_message(text)

    def update_status(self) -> None:
        busy = any(p.job and p.job.running() for p in (self.chat, self.training))
        kind, detail = self._model_state
        if self.ctx.settings.resolved_model_root() is None:
            self.topbar.set_status("missing", "Dossier du modèle introuvable", "Indique le dossier du modèle dans Paramètres")
        elif kind == "checking":
            self.topbar.set_status("checking", "Vérification du modèle…", "Le logiciel vérifie que le Python du modèle a toutes ses bibliothèques")
        elif kind == "broken":
            self.topbar.set_status("broken", "Modèle indisponible", (detail or "Le modèle ne démarre pas") + "\nClique pour ouvrir les paramètres.")
        elif busy:
            self.topbar.set_status("busy", "Modèle au travail…", "Le modèle tourne en arrière-plan, console masquée")
        else:
            self.topbar.set_status("ready", "Modèle prêt · console masquée", detail or "Le modèle tourne en arrière-plan, console masquée")

    def _on_pill(self) -> None:
        if self._model_state[0] in ("broken", "checking") or self.ctx.settings.resolved_model_root() is None:
            self.show_settings()

    def check_model(self) -> None:
        """Vérifie en arrière-plan que le modèle démarre vraiment (ce n'est pas le cas si le Python n'a pas scikit-learn, par exemple).
        Si le réglage « Python du modèle » est vide et que le Python du logiciel ne convient pas, cherche un Python équipé et le mémorise."""
        root = self.ctx.settings.resolved_model_root()
        if root is None:
            self._model_state = ("missing", "")
            self.update_status()
            return
        if self._model_job and self._model_job.running():
            return
        self._model_state = ("checking", "")
        self.update_status()
        settings = self.ctx.settings

        def work(emit, cancel):
            python = python_executable(settings.python_path, str(root))
            info, detected = (pythons.probe(python) if python else {"python": "", "ok": False, "missing": [], "error": "aucun Python configuré"}), False
            if not info["ok"] and not settings.python_path:
                alt = pythons.detect(root, exclude={python})
                if alt:
                    info, detected = alt, True
            if not info["ok"] and not info["python"]:
                return {"ok": False, "python": "", "message": "Aucun Python équipé pour le modèle n'a été trouvé : Paramètres → Modèles de prédiction → « Parcourir » (Python 3.12) puis « Installer les dépendances »."}
            if not info["ok"]:
                miss = ", ".join(info.get("missing") or [])
                return {"ok": False, "python": info["python"], "message": f"Le Python utilisé ({info['python']}) n'a pas : {miss or info.get('error')}."}
            try:
                ping = BridgeRunner(info["python"], root).run("ping", [], cancel=cancel)
            except BridgeError as e:
                return {"ok": False, "python": info["python"], "message": str(e)}
            return {"ok": True, "python": info["python"], "detected": detected, "version": info["version"], "mmlab": ping.get("mmlab")}

        bridge = JobBridge(self)
        bridge.done.connect(self._on_model_checked)
        bridge.failed.connect(lambda m, k, tr: self._on_model_checked({"ok": False, "message": m}))
        self._model_bridge = bridge
        self._model_job = Job(work, None, bridge.done.emit, bridge.failed.emit).start()

    def _on_model_checked(self, r: dict) -> None:
        if r.get("ok"):
            if r.get("detected"):
                self.ctx.settings.python_path = r["python"]
                self.ctx.save_settings()
                self.toast("Python du modèle détecté automatiquement")
            self._model_state = ("ready", f"MMLab {r.get('mmlab')} · Python {r.get('version')} · {r.get('python')}")
        else:
            self._model_state = ("broken", r.get("message", ""))
        self.update_status()

    # -- navigation ---------------------------------------------------------------------------------------------------
    def _set_crumb(self, page: str) -> None:
        if page == "training":
            self.topbar.set_crumb(t("mode.training"), "training")
        elif page == "settings":
            self.topbar.set_crumb(t("set.title"), None)
        else:
            mode = self.chat.mode if self.chat.mode in ("offline", "speed", "training") else "offline"
            self.topbar.set_crumb(t("mode." + mode), mode)

    def show_chat(self, new: bool = False, mode: str | None = None) -> None:
        if new:
            self.chat.new_chat(mode)
        self.stack.setCurrentWidget(self.chat)
        self._on_chat_mode(self.chat.mode)

    def open_chat(self, chat_id: str) -> None:
        self.chat.open_chat(chat_id)
        self.stack.setCurrentWidget(self.chat)

    def show_training(self, symbol: str = "") -> None:
        self.training.prefill(symbol or "")
        self.stack.setCurrentWidget(self.training)
        self.sidebar.set_active("training")
        self._set_crumb("training")

    def show_settings(self) -> None:
        self.settings_page.load()
        self.stack.setCurrentWidget(self.settings_page)
        self.sidebar.set_active("")
        self._set_crumb("settings")

    def _on_chat_mode(self, mode: str) -> None:
        if self.stack.currentWidget() is self.chat:
            self.sidebar.set_active(mode if mode in ("offline", "speed") else "training")
            self._set_crumb("chat" if mode != "training" else "training")
            if mode == "training":
                self.topbar.set_crumb(t("mode.training"), "training")

    # -- historique ---------------------------------------------------------------------------------------------------
    def refresh_history(self, selected: str | None = None) -> None:
        self.sidebar.refresh(self.ctx.store.list_chats(), selected or self.chat.chat_id)

    def _rename_chat(self, chat_id: str, title: str) -> None:
        self.ctx.store.update_chat(chat_id, title=title)
        self.refresh_history()

    def _delete_chat(self, chat_id: str) -> None:
        self.ctx.store.delete_chats([chat_id])
        if self.chat.chat_id == chat_id:
            self.chat.new_chat()
        self.refresh_history()

    # -- réglages -----------------------------------------------------------------------------------------------------
    def _on_collapsed(self, collapsed: bool) -> None:
        self.topbar.set_sidebar_collapsed(collapsed)
        self.ctx.settings.sidebar_collapsed = collapsed
        self.ctx.save_settings()

    def _on_settings_changed(self) -> None:
        self.sidebar.set_user(self.ctx.settings.display_name())
        self.chat.refresh_environment()
        self.check_model()
        if theme.resolve(self.ctx.settings.theme) != theme.NAME:
            self.rebuild("settings")

    def _on_data_changed(self) -> None:
        self.chat.refresh_profiles()
        self.training.reload_profiles()
        if self.chat.chat_id and not self.ctx.store.get_chat(self.chat.chat_id):
            self.chat.new_chat()
        self.refresh_history()

    def rebuild(self, page: str = "chat") -> None:
        """Change de thème en direct : les couleurs sont lues à la construction des widgets, on reconstruit donc la fenêtre (même position, même page)."""
        theme.apply(self.ctx.settings.theme)
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(theme.qss())
        new = MainWindow(self.ctx, start_page=page, start_chat=self.chat.chat_id if page == "chat" else None)
        new.setGeometry(self.geometry())
        new.show()
        if app is not None:
            app.main_window = new  # type: ignore[attr-defined]  (garde une référence, sinon la nouvelle fenêtre serait détruite)
        self._successor = new
        self._status_timer.stop()
        self.close()

    def closeEvent(self, event) -> None:  # noqa: N802
        for page in (self.chat, self.training):
            if page.job and page.job.running():
                page.job.cancel()  # arrête proprement le processus du modèle
        super().closeEvent(event)
