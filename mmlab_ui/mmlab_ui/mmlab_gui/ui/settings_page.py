"""Page « Paramètres » (prototype) : une colonne de 860 px, des cartes à lignes « libellé 150 px | champ »."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QDate, QUrl, Qt, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDateEdit, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
                               QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from .. import config, i18n, paths
from ..core import mistral, pythons
from ..core.jobs import Job
from ..core.profiles import MARKET_LABELS
from ..core.runner import BridgeRunner, python_executable
from ..i18n import t
from . import theme
from .bridge import JobBridge
from .context import AppContext
from .fmt import human_bytes, to_local
from .widgets import AL, StatusLabel

MARKET_NOTE = {"crypto": "Binance", "equity": "Bourse", "etf": "règles « actions »", "fx": "Devises", "futures": "Contrats à terme"}
THEME_LABELS = [("auto", "Automatique"), ("dark", "Sombre"), ("light", "Clair")]


def _lbl(text: str, muted: bool = False, size: int = 14, bold: bool = False) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet(f"color: {theme.MUTED if muted else theme.TEXT}; font-size: {size}px;" + (" font-weight: 600;" if bold else ""))
    return lab


def _card(title: str) -> tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setObjectName("Card")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(18, 16, 18, 16)
    lay.setSpacing(12)
    lay.addWidget(_lbl(title, size=15, bold=True))
    return card, lay


def _row(label: str, field: QWidget) -> QWidget:
    """Ligne du prototype : libellé gris de 150 px, puis le champ."""
    w = QWidget()
    g = QGridLayout(w)
    g.setContentsMargins(0, 0, 0, 0)
    g.setHorizontalSpacing(10)
    lab = _lbl(label, muted=True, size=13)
    lab.setFixedWidth(150)
    g.addWidget(lab, 0, 0)
    g.addWidget(field, 0, 1)
    g.setColumnStretch(1, 1)
    return w


def _flex(*widgets: QWidget, stretch_first: bool = True) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(8)
    for i, x in enumerate(widgets):
        lay.addWidget(x, 1 if (i == 0 and stretch_first) else 0)
    if not stretch_first:
        lay.addStretch(1)
    return w


class AddModelDialog(QDialog):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(t("set.add_model"))
        self.setMinimumWidth(380)
        form = QFormLayout(self)
        self.name = QLineEdit()
        self.market = QComboBox()
        for key, label in MARKET_LABELS.items():
            self.market.addItem(label, key)
        form.addRow(t("set.model_name"), self.name)
        form.addRow(t("set.model_market"), self.market)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        form.addRow(box)


class SettingsPage(QWidget):
    settings_changed = Signal()
    data_changed = Signal()  # modèles ajoutés / retirés, chats supprimés
    toast = Signal(str)
    model_check_requested = Signal()  # le Python ou le dossier du modèle a changé : revérifier que le modèle démarre

    def __init__(self, ctx: AppContext, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Content")
        self.ctx = ctx
        self._bridge: JobBridge | None = None
        self._job: Job | None = None
        self._chat_rows: list[tuple[QCheckBox, dict]] = []
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        wrap = QHBoxLayout(inner)
        wrap.setContentsMargins(24, 8, 24, 40)
        col = QWidget()
        col.setMaximumWidth(860)
        self.lay = QVBoxLayout(col)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(16)
        wrap.addStretch(1)
        wrap.addWidget(col, 100)
        wrap.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll)

        h1 = QLabel(t("set.title"))
        h1.setStyleSheet("font-size: 24px; font-weight: 600;")
        self.lay.addWidget(h1)
        self._build_profile()
        self._build_mistral()
        self._build_models()
        self._build_data()
        self._build_storage()
        self.lay.addWidget(_lbl(t("set.later"), muted=True, size=12))
        self.save_btn = QPushButton(t("set.save"))
        self.save_btn.setProperty("primary", True)
        self.save_btn.setStyleSheet("padding: 10px 22px;")
        self.save_btn.clicked.connect(self.save)
        self.lay.addWidget(_flex(self.save_btn, stretch_first=False))
        self.lay.addStretch(1)
        self.load()

    # -- cartes -------------------------------------------------------------------------------------------------------
    def _build_profile(self) -> None:
        card, lay = _card(t("set.profile"))
        self.user_name = QLineEdit()
        self.language = QComboBox()
        self.language.addItem("Français", "fr")
        self.language.addItem("English", "en")
        self.theme_combo = QComboBox()
        for key, label in THEME_LABELS:
            self.theme_combo.addItem(label, key)
        lay.addWidget(_row(t("set.user_name"), self.user_name))
        lay.addWidget(_row(t("set.language"), self.language))
        lay.addWidget(_row("Thème", self.theme_combo))
        self.lay.addWidget(card)

    def _build_mistral(self) -> None:
        card, lay = _card(t("set.mistral"))
        self.api_key = QLineEdit()
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key.setPlaceholderText(t("set.api_key_ph"))
        save_key, test_key = QPushButton("Enregistrer"), QPushButton("Tester")
        save_key.clicked.connect(self._save_key)
        test_key.clicked.connect(self._test_key)
        self.key_status = StatusLabel("", "none", 12)
        self.mistral_model = QLineEdit()
        lay.addWidget(_flex(self.api_key, save_key, test_key))
        lay.addWidget(self.key_status)
        lay.addWidget(_row(t("set.mistral_model"), self.mistral_model))
        lay.addWidget(_lbl("Mistral ne modifie jamais le verdict : il relit et met en forme la réponse.", muted=True, size=12))
        self.lay.addWidget(card)

    def _build_models(self) -> None:
        card, lay = _card("Modèles de prédiction")
        self.model_root = QLineEdit()
        self.model_root.setPlaceholderText(t("set.model_root_hint"))
        b1 = QPushButton(t("set.browse"))
        b1.clicked.connect(lambda: self._browse_dir(self.model_root))
        self.python_path = QLineEdit()
        self.python_path.setPlaceholderText("Vide = celui du logiciel")
        b2 = QPushButton(t("set.browse"))
        b2.clicked.connect(self._browse_python)
        lay.addWidget(_row(t("set.model_root"), _flex(self.model_root, b1)))
        detect = QPushButton("Détecter")
        detect.setToolTip("Cherche un Python qui possède numpy, pandas, scipy, scikit-learn et joblib")
        detect.clicked.connect(self._detect_python)
        lay.addWidget(_row(t("set.python"), _flex(self.python_path, b2, detect)))
        self.model_table = QTableWidget(0, 2)
        self.model_table.horizontalHeader().hide()
        self.model_table.verticalHeader().hide()
        self.model_table.setShowGrid(False)
        self.model_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.model_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.model_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.model_table.horizontalHeader().setStretchLastSection(True)
        self.model_table.setMaximumHeight(176)
        lay.addWidget(self.model_table)
        add, ren, rem, test = QPushButton(t("set.add_model")), QPushButton(t("hist.rename")), QPushButton(t("set.remove_model")), QPushButton(t("set.test_model"))
        self.install_btn = QPushButton("Installer les dépendances")
        self.install_btn.setToolTip("Installe numpy, pandas, scipy, scikit-learn et joblib dans le Python du modèle (pip, sans fenêtre)")
        self.install_btn.clicked.connect(self._install_deps)
        rem.setProperty("danger", True)
        add.clicked.connect(self._add_model)
        ren.clicked.connect(self._rename_model)
        rem.clicked.connect(self._remove_model)
        test.clicked.connect(self._test_model)
        lay.addWidget(_flex(add, ren, rem, test, self.install_btn, stretch_first=False))
        self.model_status = StatusLabel("", "none", 12)
        lay.addWidget(self.model_status)
        self.lay.addWidget(card)

    def _build_data(self) -> None:
        card, lay = _card(t("set.data"))
        source = QLineEdit("Binance")
        source.setReadOnly(True)
        self.downloads_dir = QLineEdit()
        b = QPushButton(t("set.browse"))
        b.clicked.connect(lambda: self._browse_dir(self.downloads_dir))
        o = QPushButton(t("set.open_folder"))
        o.clicked.connect(self._open_downloads)
        self.quote = QLineEdit()
        self.quote.setMaximumWidth(120)
        lay.addWidget(_row("Source", source))
        lay.addWidget(_row("Dossier", _flex(self.downloads_dir, b, o)))
        lay.addWidget(_row(t("set.quote"), self.quote))
        self.lay.addWidget(card)

    def _build_storage(self) -> None:
        card, lay = _card(t("set.storage"))
        self.storage_info = _lbl("", muted=True, size=12)
        lay.addWidget(self.storage_info)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedHeight(200)
        scroll.setStyleSheet(f"QScrollArea {{ border: 1px solid {theme.BORDER}; border-radius: 9px; }}")
        self.stor_body = QWidget()
        self.stor_lay = QVBoxLayout(self.stor_body)
        self.stor_lay.setContentsMargins(0, 0, 0, 0)
        self.stor_lay.setSpacing(0)
        scroll.setWidget(self.stor_body)
        lay.addWidget(scroll)
        self.date_from, self.date_to = QDateEdit(QDate.currentDate().addDays(-30)), QDateEdit(QDate.currentDate())
        for d in (self.date_from, self.date_to):
            d.setCalendarPopup(True)
            d.setDisplayFormat("dd/MM/yyyy")
        pick = QPushButton(t("set.select_range"))
        pick.clicked.connect(self._check_range)
        delete = QPushButton(t("set.delete_selected"))
        delete.setProperty("danger", True)
        delete.clicked.connect(self._delete_checked)
        lay.addWidget(_flex(_lbl("Du", muted=True, size=13), self.date_from, _lbl("au", muted=True, size=13), self.date_to, pick, delete, stretch_first=False))
        self.lay.addWidget(card)

    # -- chargement / enregistrement ----------------------------------------------------------------------------------
    def load(self) -> None:
        s = self.ctx.settings
        self.user_name.setText(s.user_name or s.display_name())
        self.language.setCurrentIndex(max(0, self.language.findData(s.language)))
        self.theme_combo.setCurrentIndex(max(0, self.theme_combo.findData(s.theme)))
        self.mistral_model.setText(s.mistral_model)
        root = s.resolved_model_root()
        self.model_root.setText(s.model_root or (str(root) if root else ""))
        self.python_path.setText(s.python_path)
        self.downloads_dir.setText(s.downloads_dir or str(s.downloads().parent))
        self.quote.setText(s.quote_asset)
        has_key = bool(config.get_api_key())
        self.key_status.set_status("ok" if has_key else "info", "Clé enregistrée" if has_key else "Aucune clé enregistrée")
        self.refresh_models()
        self.refresh_storage()

    def save(self) -> None:
        s = self.ctx.settings
        s.user_name = self.user_name.text().strip()
        s.language = self.language.currentData() or "fr"
        s.theme = self.theme_combo.currentData() or "auto"
        s.mistral_model = self.mistral_model.text().strip() or "mistral-small-latest"
        s.model_root = self.model_root.text().strip()
        s.python_path = self.python_path.text().strip()
        downloads = self.downloads_dir.text().strip()
        s.downloads_dir = "" if downloads == str(paths.default_downloads()) else downloads
        s.quote_asset = (self.quote.text().strip() or "USDT").upper()
        self.ctx.save_settings()
        i18n.set_language(s.language)
        self.toast.emit("Paramètres enregistrés")
        self.settings_changed.emit()

    # -- Mistral ------------------------------------------------------------------------------------------------------
    def _save_key(self) -> None:
        where = config.set_api_key(self.api_key.text())
        self.api_key.clear()
        if where == "supprimée":
            self.key_status.set_status("info", "Clé supprimée")
        else:
            self.key_status.set_status("ok", t("set.api_key_saved", where=where))
            self.toast.emit("Clé enregistrée")

    def _test_key(self) -> None:
        key = self.api_key.text().strip() or config.get_api_key()
        self.key_status.set_status("none", "…")
        bridge = JobBridge(self)
        bridge.done.connect(lambda r: self.key_status.set_status("ok" if r[0] else "warn", r[1]))
        bridge.failed.connect(lambda m, k, tr: self.key_status.set_status("warn", m))
        self._bridge = bridge
        self._job = Job(lambda emit, cancel: mistral.test_key(key), None, bridge.done.emit, bridge.failed.emit).start()

    # -- modèle de prédiction -----------------------------------------------------------------------------------------
    def _browse_dir(self, edit: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, t("set.browse"), edit.text() or str(Path.home()))
        if d:
            if edit is self.model_root:
                root = paths.normalize_model_root(Path(d))
                if root is None:
                    QMessageBox.warning(self, t("common.error"), t("chat.not_a_model_root"))
                    return
                d = str(root)
            edit.setText(d)

    def _browse_python(self) -> None:
        f, _flt = QFileDialog.getOpenFileName(self, t("set.python"), self.python_path.text() or str(Path.home()), "Python (python*.exe python*);;*")
        if f:
            self.python_path.setText(f)

    def _model_root_for_tools(self) -> Path | None:
        typed = self.model_root.text().strip()
        found = paths.normalize_model_root(Path(typed)) if typed else None
        return found or self.ctx.settings.resolved_model_root()

    def _detect_python(self) -> None:
        root = self._model_root_for_tools()
        self.model_status.set_status("none", "Recherche d'un Python équipé pour le modèle…")
        bridge = JobBridge(self)
        bridge.event.connect(lambda ev: self.model_status.set_status("none", "Essai de " + ev.get("text", "")) if ev.get("type") == "step" else None)
        bridge.done.connect(self._on_detected)
        bridge.failed.connect(lambda m, k, tr: self.model_status.set_status("warn", m))
        self._bridge = bridge
        self._job = Job(lambda emit, cancel: pythons.detect(root, on_try=lambda p: emit({"type": "step", "text": p})), bridge.event.emit, bridge.done.emit, bridge.failed.emit).start()

    def _on_detected(self, info) -> None:
        if not info:
            self.model_status.set_status("warn", "Aucun Python avec numpy, pandas, scipy, scikit-learn et joblib n'a été trouvé. Utilise « Installer les dépendances ».")
            return
        self.python_path.setText(info["python"])
        self.ctx.settings.python_path = info["python"]
        self.ctx.save_settings()
        self.model_status.set_status("ok", f"Python {info['version']} détecté : {info['python']} (toutes les dépendances sont présentes). Enregistré.")
        self.model_check_requested.emit()

    def _install_deps(self) -> None:
        root = self._model_root_for_tools()
        python = python_executable(self.python_path.text().strip(), str(root or ""))
        if not python:
            self.model_status.set_status("warn", "Choisis d'abord un Python (« Parcourir » ou « Détecter ») : le logiciel installé en exécutable n'en embarque pas pour le modèle.")
            return
        info = pythons.probe(python)
        cmd, label = pythons.install_plan(python, info.get("version", ""), root)
        warn = ""
        if info.get("version") and not info["version"].startswith("3.12"):
            warn = f"\n\nAttention : ce Python est en {info['version']} ; le modèle a été testé en 3.12."
        r = QMessageBox.question(self, "Installer les dépendances", f"pip va installer dans\n{python}\n\n{label}.{warn}\n\nContinuer ?")
        if r != QMessageBox.StandardButton.Yes:
            return
        self.install_btn.setEnabled(False)
        self.model_status.set_status("none", "Installation en cours…")
        bridge = JobBridge(self)
        bridge.event.connect(lambda ev: self.model_status.set_status("none", ev.get("text", "")) if ev.get("type") == "step" else None)
        bridge.done.connect(self._on_installed)
        bridge.failed.connect(lambda m, k, tr: (self.install_btn.setEnabled(True), self.model_status.set_status("warn", m)))
        self._bridge = bridge

        def work(emit, cancel):
            code = pythons.run_pip(cmd, lambda line: emit({"type": "step", "text": line[:150]}), cancel)
            return {"code": code, "after": pythons.probe(python), "python": python}

        self._job = Job(work, bridge.event.emit, bridge.done.emit, bridge.failed.emit).start()

    def _on_installed(self, r: dict) -> None:
        self.install_btn.setEnabled(True)
        after = r["after"]
        if after["ok"]:
            self.model_status.set_status("ok", f"Dépendances installées dans {r['python']} (Python {after['version']}).")
            self.toast.emit("Dépendances installées")
            self.model_check_requested.emit()
        else:
            miss = ", ".join(after.get("missing") or [])
            self.model_status.set_status("warn", f"pip a terminé (code {r['code']}) mais il manque encore : {miss}. Essaie avec un Python 3.12 (version testée du modèle) via « Parcourir ».")

    def _open_downloads(self) -> None:
        d = self.ctx.settings.downloads()
        d.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def _test_model(self) -> None:
        self.model_status.set_status("none", "…")
        runner = BridgeRunner(self.python_path.text().strip(), self.model_root.text().strip())
        bridge = JobBridge(self)
        bridge.done.connect(lambda r: self.model_status.set_status("ok", f"MMLab {r.get('mmlab')} · Python {r.get('python')} · numpy {r.get('numpy')} · pandas {r.get('pandas')} · scikit-learn {r.get('scikit_learn')}"))
        bridge.failed.connect(lambda m, k, tr: self.model_status.set_status("warn", m + ("  —  " + tr.strip().splitlines()[-1] if tr.strip() else "")))
        self._bridge = bridge
        self._job = Job(lambda emit, cancel: runner.run("ping", [], cancel=cancel), None, bridge.done.emit, bridge.failed.emit).start()

    # -- modèles (profils) --------------------------------------------------------------------------------------------
    def refresh_models(self) -> None:
        profiles = self.ctx.book.profiles
        self.model_table.setRowCount(len(profiles))
        for r, p in enumerate(profiles):
            a, b = QTableWidgetItem(p.name), QTableWidgetItem(MARKET_NOTE.get(p.market, p.market_label))
            a.setData(Qt.ItemDataRole.UserRole, p.id)
            b.setForeground(QColor(theme.MUTED))
            self.model_table.setItem(r, 0, a)
            self.model_table.setItem(r, 1, b)
        self.model_table.resizeColumnToContents(0)

    def _add_model(self) -> None:
        dlg = AddModelDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                self.ctx.book.add(dlg.name.text(), dlg.market.currentData())
            except ValueError as e:
                QMessageBox.warning(self, t("common.error"), str(e))
                return
            self.refresh_models()
            self.data_changed.emit()

    def _current_profile_id(self) -> str | None:
        it = self.model_table.item(self.model_table.currentRow(), 0) if self.model_table.currentRow() >= 0 else None
        return it.data(Qt.ItemDataRole.UserRole) if it else None

    def _rename_model(self) -> None:
        pid = self._current_profile_id()
        p = self.ctx.book.get(pid) if pid else None
        if p:
            text, ok = QInputDialog.getText(self, t("hist.rename_title"), t("hist.rename_label"), text=p.name)
            if ok and text.strip():
                self.ctx.book.rename(pid, text)
                self.refresh_models()
                self.data_changed.emit()

    def _remove_model(self) -> None:
        pid = self._current_profile_id()
        if pid and len(self.ctx.book.profiles) > 1:
            self.ctx.book.remove(pid)  # les fichiers de l'espace de travail ne sont pas effacés
            self.refresh_models()
            self.data_changed.emit()

    # -- stockage : une ligne par chat, comme le prototype ------------------------------------------------------------
    def refresh_storage(self) -> None:
        store = self.ctx.store
        dl = self.ctx.settings.downloads()
        dl_size = sum(f.stat().st_size for f in dl.glob("*") if f.is_file()) if dl.exists() else 0
        self.storage_info.setText(t("set.storage_info", hist=human_bytes(store.file_size()), dl=human_bytes(dl_size)))
        while self.stor_lay.count():
            item = self.stor_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._chat_rows = []
        chats = store.list_chats()
        if not chats:
            self.stor_lay.addWidget(_lbl(t("set.storage_empty"), muted=True, size=13))
            return
        for c in chats:
            row = QWidget()
            row.setStyleSheet(f"border-bottom: 1px solid {theme.BORDER};")
            rl = QHBoxLayout(row)
            rl.setContentsMargins(12, 8, 12, 8)
            box = QCheckBox(f"{c.get('title', '')} · {c.get('profile_name') or ''}")
            date = QLabel(to_local(c["created_at"]).strftime("%d/%m/%Y"))
            date.setStyleSheet(f"color: {theme.MUTED}; font-size: 13px; border: none;")
            rl.addWidget(box, 1)
            rl.addWidget(date)
            self.stor_lay.addWidget(row)
            self._chat_rows.append((box, c))
        self.stor_lay.addStretch(1)

    def _check_range(self) -> None:
        a, b = self.date_from.date().toString("yyyy-MM-dd"), self.date_to.date().toString("yyyy-MM-dd")
        if a > b:
            a, b = b, a
        for box, c in self._chat_rows:
            day = to_local(c["created_at"]).date().isoformat()
            box.setChecked(a <= day <= b)

    def _delete_checked(self) -> None:
        ids = [c["id"] for box, c in self._chat_rows if box.isChecked()]
        if not ids:
            return
        if QMessageBox.question(self, t("set.delete_selected"), t("set.delete_confirm", n=len(ids))) != QMessageBox.StandardButton.Yes:
            return
        self.ctx.store.delete_chats(ids)
        self.ctx.store.vacuum()
        self.refresh_storage()
        self.data_changed.emit()
        self.toast.emit(f"{len(ids)} chat(s) supprimé(s)")
