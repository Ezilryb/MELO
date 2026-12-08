"""Page « Entraînement » : visualiser l'entraînement sans passer par l'invite de commande.

Haut : petit carré qui déplie le choix du modèle et du marché (+ téléchargement automatique).
Onglets : Données (fichiers d'entraînement) · Entraînement (suivi en direct) · Statistiques du modèle.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMessageBox, QProgressBar, QPushButton, QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton,
                               QVBoxLayout, QWidget)

from ..core.extract import compact_stats, study_charts
from ..core.jobs import Job
from ..core.profiles import Profile
from ..core.verdict import STUDY_TEXT
from ..i18n import t
from . import theme
from .bridge import JobBridge
from .cards import ErrorCard, TrainingResultCard
from .context import AppContext
from .fmt import human_bytes, human_duration
from .icons import make_icon
from .widgets import ChartView, StatusLabel, Tile, chart_block

AL = Qt.AlignmentFlag
STAGE_ORDER = ("inner_cv", "outer_wf", "candidate", "final_test")
STAGE_NAME = {"inner_cv": "réglage", "outer_wf": "validation glissante", "candidate": "essai compté", "final_test": "test final"}
PHASES = [("data", "train.phase.data"), ("inner_cv", "train.phase.inner_cv"), ("outer_wf", "train.phase.outer_wf"), ("candidate", "train.phase.candidate"),
          ("final_test", "train.phase.final_test"), ("reports", "train.phase.reports")]


def _lbl(text: str, color: str | None = None, size: int = 13, bold: bool = False, wrap: bool = True) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(wrap)
    lab.setStyleSheet(f"color: {color or theme.TEXT}; font-size: {size}px;" + (" font-weight: 600;" if bold else ""))
    return lab


def _profile_label(p: Profile) -> str:
    """« Crypto » (et non « Crypto · Crypto ») quand le nom du modèle est celui du marché."""
    return p.name if p.name.strip().lower() == p.market_label.strip().lower() else f"{p.name}  ·  {p.market_label}"


def _table(headers: list[str]) -> QTableWidget:
    tbl = QTableWidget(0, len(headers))
    tbl.setHorizontalHeaderLabels(headers)
    tbl.verticalHeader().setVisible(False)
    tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    tbl.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    tbl.setShowGrid(False)
    tbl.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    tbl.horizontalHeader().setStretchLastSection(True)
    return tbl


def _clear(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w:
            w.setParent(None)
            w.deleteLater()
        elif item.layout():
            _clear(item.layout())


class TrainingPage(QWidget):
    chat_changed = Signal(str)

    def __init__(self, ctx: AppContext, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Content")
        self.ctx = ctx
        self.selected_symbol: str | None = None
        self.job: Job | None = None
        self._bridge: JobBridge | None = None
        self._t0 = 0.0
        self._stages_seen: set[str] = set()
        self._auc: dict[int, float] = {}
        self._phase_state: dict[str, str] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(26, 14, 26, 18)
        root.setSpacing(12)

        # -- en-tête : petit carré qui déplie le choix du modèle et du marché ------------------------------------------
        head = QHBoxLayout()
        head.setSpacing(12)
        self.picker_btn = QToolButton()
        self.picker_btn.setCheckable(True)
        self.picker_btn.setChecked(True)
        self.picker_btn.setFixedSize(42, 42)
        self.picker_btn.setIcon(make_icon("model", theme.ICON, 20))
        self.picker_btn.setToolTip(t("train.picker"))
        self.picker_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.picker_btn.setStyleSheet(f"QToolButton {{ background: {theme.SURFACE}; border: 1px solid {theme.BORDER_STRONG}; border-radius: 6px; }}"
                                      f"QToolButton:hover {{ background: {theme.SURFACE_HI}; }} QToolButton:checked {{ border: 1px solid {theme.ICON}; }}")
        self.picker_btn.toggled.connect(self._toggle_panel)
        title = QVBoxLayout()
        title.setSpacing(0)
        title.addWidget(_lbl(t("train.title"), theme.TEXT, 22, bold=True, wrap=False))
        self.summary = _lbl("", theme.MUTED, 12, wrap=False)
        title.addWidget(self.summary)
        head.addWidget(self.picker_btn)
        head.addLayout(title, 1)
        root.addLayout(head)

        # -- panneau déplié : modèle + marché ------------------------------------------------------------------------------
        self.panel = QFrame()
        self.panel.setObjectName("Card")
        pl = QGridLayout(self.panel)
        pl.setContentsMargins(16, 14, 16, 14)
        pl.setHorizontalSpacing(12)
        pl.setVerticalSpacing(8)
        self.profile_combo = QComboBox()
        self.profile_combo.currentIndexChanged.connect(self._on_profile)
        self.market_edit = QLineEdit()
        self.market_edit.setPlaceholderText(t("train.market_hint"))
        self.market_edit.returnPressed.connect(self._download)
        self.market_edit.textEdited.connect(lambda _t: self._select_symbol(None))
        self.dl_btn = QPushButton(t("train.download"))
        self.dl_btn.setProperty("primary", True)
        self.dl_btn.clicked.connect(self._download)
        self.dl_status = StatusLabel("", "none", 12)
        self.dl_bar = QProgressBar()
        self.dl_bar.setRange(0, 0)
        self.dl_bar.setFixedHeight(6)
        self.dl_bar.setTextVisible(False)
        self.dl_bar.hide()
        pl.addWidget(_lbl(t("train.model"), theme.MUTED, 12), 0, 0)
        pl.addWidget(self.profile_combo, 0, 1)
        pl.addWidget(_lbl(t("train.market"), theme.MUTED, 12), 1, 0)
        pl.addWidget(self.market_edit, 1, 1)
        pl.addWidget(self.dl_btn, 1, 2)
        pl.addWidget(self.dl_bar, 2, 0, 1, 3)
        pl.addWidget(self.dl_status, 3, 0, 1, 3)
        pl.setColumnStretch(1, 1)
        root.addWidget(self.panel)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_data_tab(), t("train.tab_data"))
        self.tabs.addTab(self._build_run_tab(), t("train.tab_run"))
        self.tabs.addTab(self._build_stats_tab(), t("train.tab_stats"))
        self.tabs.currentChanged.connect(self._on_tab)
        root.addWidget(self.tabs, 1)

        self._tick = QTimer(self)
        self._tick.setInterval(1000)
        self._tick.timeout.connect(self._update_elapsed)
        self.reload_profiles()

    # =================================================================================================================
    # Construction des onglets
    # =================================================================================================================
    def _build_data_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 12, 0, 0)
        lay.setSpacing(10)
        lay.addWidget(_lbl(t("train.files"), theme.TEXT, 14, bold=True))
        self.ds_table = _table([t("train.dataset_col.symbol"), t("train.dataset_col.bars"), t("train.dataset_col.period"), t("train.dataset_col.source")])
        self.ds_table.itemSelectionChanged.connect(self._on_dataset_selected)
        lay.addWidget(self.ds_table, 1)
        row = QHBoxLayout()
        browse = QPushButton(t("train.browse"))
        browse.clicked.connect(self._browse_csv)
        opn = QPushButton(t("set.open_folder"))
        opn.clicked.connect(self._open_downloads)
        self.folder_label = _lbl("", theme.DIM, 12, wrap=False)
        row.addWidget(browse)
        row.addWidget(opn)
        row.addWidget(self.folder_label, 1)
        lay.addLayout(row)
        lay.addWidget(_lbl("Fichiers déjà téléchargés (double-clic pour les importer)", theme.MUTED, 12))
        self.dl_table = _table(["Fichier", "Taille", "Date"])
        self.dl_table.setMaximumHeight(170)
        self.dl_table.itemDoubleClicked.connect(self._import_downloaded)
        lay.addWidget(self.dl_table)
        return w

    def _build_run_tab(self) -> QWidget:
        w = QWidget()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(0, 12, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 8, 0)
        lay.setSpacing(12)

        params = QHBoxLayout()
        params.setSpacing(14)
        params.addWidget(_lbl(t("train.final_bars"), theme.MUTED, 12, wrap=False))
        self.final_bars = QSpinBox()
        self.final_bars.setRange(100, 3000)
        self.final_bars.setSingleStep(50)
        self.final_bars.setValue(self.ctx.settings.final_bars)
        params.addWidget(self.final_bars)
        self.fast_box = QCheckBox(t("train.fast"))
        self.fast_box.setChecked(self.ctx.settings.fast_training)
        params.addWidget(self.fast_box)
        self.panel_box = QCheckBox(t("train.panel"))
        self.panel_box.setToolTip(t("train.panel_tip"))
        params.addWidget(self.panel_box)
        params.addStretch(1)
        self.start_btn = QPushButton(t("train.start"))
        self.start_btn.setProperty("primary", True)
        self.start_btn.clicked.connect(self._start)
        self.stop_btn = QPushButton(t("train.stop"))
        self.stop_btn.clicked.connect(self._stop)
        self.stop_btn.hide()
        params.addWidget(self.start_btn)
        params.addWidget(self.stop_btn)
        lay.addLayout(params)
        self.target_label = StatusLabel("", "none", 12)
        lay.addWidget(self.target_label)

        # suivi en direct
        self.live = QFrame()
        self.live.setObjectName("Card")
        ll = QVBoxLayout(self.live)
        ll.setContentsMargins(18, 14, 18, 14)
        ll.setSpacing(8)
        self.live_title = _lbl(t("train.running"), theme.TEXT, 14, bold=True)
        ll.addWidget(self.live_title)
        self.phase_labels: dict[str, QLabel] = {}
        self.phase_icons: dict[str, QLabel] = {}
        for key, tkey in PHASES:
            row = QHBoxLayout()
            row.setSpacing(8)
            ic = QLabel()
            ic.setFixedSize(16, 16)
            lab = _lbl("", theme.DIM, 13, wrap=False)
            self.phase_icons[key], self.phase_labels[key] = ic, lab
            row.addWidget(ic)
            row.addWidget(lab, 1)
            ll.addLayout(row)
        counters = QHBoxLayout()
        self.tile_elapsed = Tile(t("train.elapsed"), "0 s")
        self.tile_trials = Tile(t("train.trials"), "0")
        counters.addWidget(self.tile_elapsed)
        counters.addWidget(self.tile_trials)
        counters.addStretch(1)
        ll.addLayout(counters)
        self.auc_chart = ChartView({"kind": "line", "title": "AUC des essais au fil de l'entraînement (0,5 = hasard)", "series": [], "y_fmt": "{:.3f}", "hline": 0.5})
        ll.addWidget(self.auc_chart)
        ll.addWidget(_lbl(t("train.recent"), theme.MUTED, 12))
        self.recent_label = _lbl("", theme.MUTED, 12)
        self.recent_label.setStyleSheet(f"color: {theme.MUTED}; font-size: 12px; font-family: {theme.MONO_FONT};")
        ll.addWidget(self.recent_label)
        self.live.hide()
        lay.addWidget(self.live)

        self.result_box = QVBoxLayout()
        lay.addLayout(self.result_box)
        lay.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        return w

    def _build_stats_tab(self) -> QWidget:
        w = QWidget()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(0, 12, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        self.stats_layout = QVBoxLayout(inner)
        self.stats_layout.setContentsMargins(0, 0, 8, 0)
        self.stats_layout.setSpacing(12)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        return w

    # =================================================================================================================
    # Sélection
    # =================================================================================================================
    def profile(self) -> Profile:
        return self.ctx.book.first(self.profile_combo.currentData())

    def reload_profiles(self) -> None:
        cur = self.profile_combo.currentData() or self.ctx.settings.last_profile
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        for p in self.ctx.book.profiles:
            self.profile_combo.addItem(_profile_label(p), p.id)
        self.profile_combo.setCurrentIndex(max(0, self.profile_combo.findData(cur)))
        self.profile_combo.blockSignals(False)
        self._on_profile()

    def prefill(self, symbol: str = "") -> None:
        """Appelé depuis le chat (« Aller à Entraînement ») : pré-remplit le marché."""
        if symbol:
            self.market_edit.setText(symbol)
            self._select_symbol(None)
        self.refresh_all()

    def _on_profile(self) -> None:
        p = self.profile()
        auto = p.can_auto_download
        self.dl_btn.setEnabled(auto)
        self.market_edit.setEnabled(True)
        self.dl_status.set_status("none" if auto else "info", "" if auto else f"Pas de téléchargement automatique pour « {p.market_label} » pour l'instant : choisis un fichier CSV dans l'onglet Données.")
        self.selected_symbol = None
        self.refresh_all()

    def _toggle_panel(self, on: bool) -> None:
        self.panel.setVisible(on)

    def _select_symbol(self, symbol: str | None) -> None:
        self.selected_symbol = symbol
        self._refresh_summary()

    def _refresh_summary(self) -> None:
        p = self.profile()
        target = self.selected_symbol or self.market_edit.text().strip()
        self.summary.setText(_profile_label(p) + (f" · {target}" if target else ""))
        ds = next((d for d in self.ctx.pipeline.list_datasets(p) if d["symbol"] == self.selected_symbol), None)
        if ds:
            self.target_label.set_status("info", f"Cible : {ds['symbol']} — {ds['n_rows']} chandelles, du {ds['start']} au {ds['end']}" + (" (données synthétiques)" if ds["synthetic"] else ""))
        elif self.market_edit.text().strip():
            self.target_label.set_status("info", f"Cible : « {self.market_edit.text().strip()} » sera téléchargé puis entraîné.")
        else:
            self.target_label.set_status("info", t("train.no_dataset"))

    # =================================================================================================================
    # Données
    # =================================================================================================================
    def refresh_all(self) -> None:
        self._refresh_datasets()
        self._refresh_downloads()
        self._refresh_summary()
        self.refresh_stats()

    def _refresh_datasets(self) -> None:
        rows = self.ctx.pipeline.list_datasets(self.profile())
        self.ds_table.blockSignals(True)
        self.ds_table.setRowCount(len(rows))
        for r, d in enumerate(rows):
            for c, txt in enumerate([d["symbol"], f"{d['n_rows']:,}".replace(",", " "), f"{d['start']} → {d['end']}", "synthétique" if d["synthetic"] else str(d["source"])[:60]]):
                self.ds_table.setItem(r, c, QTableWidgetItem(txt))
            if d["symbol"] == self.selected_symbol:
                self.ds_table.selectRow(r)
        self.ds_table.blockSignals(False)
        self.folder_label.setText(f"{t('train.downloads_folder')} : {self.ctx.settings.downloads()}")

    def _refresh_downloads(self) -> None:
        files = self.ctx.pipeline.list_downloads()
        self.dl_table.setRowCount(len(files))
        for r, f in enumerate(files):
            for c, txt in enumerate([f["name"], human_bytes(f["bytes"]), datetime.fromtimestamp(f["mtime"]).strftime("%d/%m/%Y %H:%M")]):
                it = QTableWidgetItem(txt)
                it.setData(Qt.ItemDataRole.UserRole, f["path"])
                self.dl_table.setItem(r, c, it)

    def _on_dataset_selected(self) -> None:
        rows = self.ds_table.selectionModel().selectedRows() if self.ds_table.selectionModel() else []
        if rows:
            sym = self.ds_table.item(rows[0].row(), 0).text()
            self.selected_symbol = sym
            self.market_edit.blockSignals(True)
            self.market_edit.setText(sym)
            self.market_edit.blockSignals(False)
            self._refresh_summary()
            self.refresh_stats()

    def _open_downloads(self) -> None:
        d = self.ctx.settings.downloads()
        d.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def _busy(self, on: bool, text: str = "", kind: str = "none") -> None:
        self.dl_bar.setVisible(on)
        self.dl_btn.setEnabled(not on and self.profile().can_auto_download)
        self.dl_status.set_status(kind, text)

    def _run_prepare(self, text: str, csv: str | None) -> None:
        if self.job and self.job.running():
            return
        profile = self.profile()
        self._busy(True, "…")
        bridge = JobBridge(self)
        bridge.event.connect(lambda ev: self.dl_status.set_status("none", ev.get("text", "")) if ev.get("type") == "step" else None)
        bridge.done.connect(self._prepare_done)
        bridge.failed.connect(lambda msg, kind, trace: self._busy(False, msg, "warn"))
        self._bridge = bridge
        pipe = self.ctx.pipeline
        self.job = Job(lambda emit, cancel: pipe.prepare(profile, text, csv, emit, cancel), bridge.event.emit, bridge.done.emit, bridge.failed.emit).start()

    def _download(self) -> None:
        text = self.market_edit.text().strip()
        if not text:
            self.dl_status.set_status("warn", "Écris d'abord un marché (Bitcoin, ETH, SOL/USDT…).")
            return
        self._run_prepare(text, None)

    def _browse_csv(self) -> None:
        start = str(self.ctx.settings.downloads() if self.ctx.settings.downloads().exists() else Path.home())
        path, _flt = QFileDialog.getOpenFileName(self, t("chat.attach_title"), start, "CSV (*.csv *.txt);;*")
        if path:
            self._run_prepare("", path)

    def _import_downloaded(self, item: QTableWidgetItem) -> None:
        path = item.data(Qt.ItemDataRole.UserRole)
        if path:
            self._run_prepare("", path)

    def _prepare_done(self, prep) -> None:
        self._busy(False, f"{prep.label} : {prep.imp.get('n_rows')} chandelles prêtes ({str(prep.imp.get('start'))[:10]} → {str(prep.imp.get('end'))[:10]}).", "ok")
        self.selected_symbol = prep.symbol
        self.market_edit.setText(prep.symbol)
        self.refresh_all()
        self.tabs.setCurrentIndex(0)

    # =================================================================================================================
    # Entraînement
    # =================================================================================================================
    def _on_tab(self, idx: int) -> None:
        if idx == 2:
            self.refresh_stats()

    def _start_panel(self, profile: Profile) -> None:
        """Modèle commun : un seul apprentissage sur tous les marchés du dépôt (au moins 3), au lieu d'un modèle par marché."""
        pipe = self.ctx.pipeline
        n_found = len(pipe.panel_datasets(profile))
        if n_found < 3:
            self.target_label.set_status("warn", t("train.panel_need", n=n_found))
            return
        n = pipe.openings_count(profile, f"panel:{profile.model_market}")
        if n > 0:
            r = QMessageBox.question(self, t("train.confirm_title"), t("train.confirm_text", symbol=t("train.panel_name"), n=n))
            if r != QMessageBox.StandardButton.Yes:
                return
        fb, fast = int(self.final_bars.value()), self.fast_box.isChecked()
        self.target_label.set_status("none", t("train.panel_info", n=n_found))
        self._reset_live()
        self._set_running(True)
        bridge = JobBridge(self)
        bridge.event.connect(self._on_event)
        bridge.done.connect(lambda res, p=profile: self._on_done(p, res))
        bridge.failed.connect(self._on_failed)
        self._bridge = bridge
        self.job = Job(lambda emit, cancel: pipe.train_panel(profile, emit, cancel, fb, fast), bridge.event.emit, bridge.done.emit, bridge.failed.emit).start()

    def _start(self) -> None:
        if self.job and self.job.running():
            return
        profile = self.profile()
        if self.panel_box.isChecked():
            self._start_panel(profile)
            return
        text = self.market_edit.text().strip()
        symbol = self.selected_symbol
        if not symbol and not text:
            self.target_label.set_status("warn", t("train.no_dataset"))
            return
        if not symbol and not profile.can_auto_download:
            self.target_label.set_status("warn", t("train.no_dataset"))
            return
        known = symbol or ""
        n = self.ctx.pipeline.openings_count(profile, known) if known else 0
        if n > 0:
            r = QMessageBox.question(self, t("train.confirm_title"), t("train.confirm_text", symbol=known, n=n))
            if r != QMessageBox.StandardButton.Yes:
                return
        fb, fast = int(self.final_bars.value()), self.fast_box.isChecked()
        self._reset_live()
        self._set_running(True)
        bridge = JobBridge(self)
        bridge.event.connect(self._on_event)
        bridge.done.connect(lambda res, p=profile: self._on_done(p, res))
        bridge.failed.connect(self._on_failed)
        self._bridge = bridge
        pipe = self.ctx.pipeline
        self.job = Job(lambda emit, cancel: pipe.train(profile, text, None, emit, cancel, fb, fast, existing_symbol=symbol), bridge.event.emit, bridge.done.emit, bridge.failed.emit).start()

    def _stop(self) -> None:
        if self.job:
            self.job.cancel()

    def _set_running(self, on: bool) -> None:
        self.start_btn.setVisible(not on)
        self.stop_btn.setVisible(on)
        self.live.setVisible(True)
        self.final_bars.setEnabled(not on)
        self.fast_box.setEnabled(not on)
        self.dl_btn.setEnabled(not on and self.profile().can_auto_download)
        self.profile_combo.setEnabled(not on)
        if on:
            self._t0 = time.monotonic()
            self._tick.start()
            self.tabs.setCurrentIndex(1)
        else:
            self._tick.stop()

    def _reset_live(self) -> None:
        self._stages_seen, self._auc = set(), {}
        self._phase_state = {k: "pending" for k, _ in PHASES}
        self._phase_state["data"] = "active"
        self._render_phases()
        self.live_title.setText(t("train.running"))
        self.recent_label.setText("")
        self.tile_trials.set_value("0")
        self.tile_elapsed.set_value("0 s")
        self.auc_chart.set_spec({"kind": "line", "title": "AUC des essais au fil de l'entraînement (0,5 = hasard)", "series": [], "y_fmt": "{:.3f}", "hline": 0.5})
        _clear(self.result_box)

    def _render_phases(self) -> None:
        for key, tkey in PHASES:
            st = self._phase_state.get(key, "pending")
            icon, icon_color, text_color = {"pending": ("circle", theme.DIM, theme.DIM), "active": ("dot", theme.MODE_COLORS["training"], theme.TEXT),
                                            "done": ("check", theme.GOOD, theme.MUTED)}[st]
            self.phase_icons[key].setPixmap(make_icon(icon, icon_color, 16).pixmap(16, 16))
            lab = self.phase_labels[key]
            lab.setText(t(tkey))
            lab.setStyleSheet(f"color: {text_color}; font-size: 13px;" + (" font-weight: 600;" if st == "active" else ""))

    def _update_elapsed(self) -> None:
        self.tile_elapsed.set_value(human_duration(time.monotonic() - self._t0))

    def _on_event(self, ev: dict) -> None:
        kind = ev.get("type")
        if kind == "started":
            self._phase_state["data"] = "done"
            self._phase_state["inner_cv"] = "active"
            self._render_phases()
        elif kind == "step" and "rapports" in ev.get("text", "").lower():
            for k in STAGE_ORDER:
                if self._phase_state.get(k) in ("active", "pending") and k in self._stages_seen:
                    self._phase_state[k] = "done"
            self._phase_state["reports"] = "active"
            self._render_phases()
        elif kind == "progress":
            by = ev.get("by_stage", {})
            self._stages_seen |= set(by)
            seen = [k for k in STAGE_ORDER if k in self._stages_seen]
            if seen:
                last = seen[-1]
                for k in STAGE_ORDER:
                    if k in seen and k != last:
                        self._phase_state[k] = "done"
                self._phase_state[last] = "active"
                if self._phase_state.get("data") != "done":
                    self._phase_state["data"] = "done"
                self._render_phases()
            self.tile_trials.set_value(str(ev.get("trials", 0)))
            lines = []
            for tr in ev.get("last", []):
                if tr.get("auc") is not None:
                    self._auc[tr["id"]] = float(tr["auc"])
                sh = tr.get("sharpe")
                lines.append(f"{STAGE_NAME.get(tr['stage'], tr['stage']):<22} {str(tr['name']):<8} {str(tr['status']):<9}"
                             + (f" AUC {tr['auc']:.3f}" if tr.get("auc") is not None else "") + (f"  Sharpe {sh:.2f}" if sh is not None else ""))
            self.recent_label.setText("\n".join(lines))
            if self._auc:
                vals = [self._auc[k] for k in sorted(self._auc)]
                self.auc_chart.set_spec({"kind": "line", "title": "AUC des essais au fil de l'entraînement (0,5 = hasard)", "y_fmt": "{:.3f}", "hline": 0.5,
                                         "series": [{"name": "AUC", "color": theme.MODE_COLORS["training"], "values": vals}]})

    def _on_done(self, profile: Profile, result: dict) -> None:
        self._set_running(False)
        for k in self._phase_state:
            self._phase_state[k] = "done"
        self._render_phases()
        self.live_title.setText(t("train.finished"))
        self.result_box.addWidget(TrainingResultCard(result))
        cid = self.ctx.flow.add_training_chat(profile, result)
        self.chat_changed.emit(cid)
        if result.get("panel"):
            self.selected_symbol = None  # l'étude du modèle commun n'est pas un jeu de données : la page Statistiques l'affiche en premier
        else:
            self.selected_symbol = result.get("symbol")
            self.market_edit.setText(result.get("symbol", ""))
        self.refresh_all()

    def _on_failed(self, message: str, kind: str, trace: str) -> None:
        self._set_running(False)
        self.live_title.setText(t("chat.cancelled") if kind == "cancel" else t("chat.error_title"))
        self.result_box.addWidget(ErrorCard(message, kind, trace))

    # =================================================================================================================
    # Statistiques du modèle
    # =================================================================================================================
    def refresh_stats(self) -> None:
        lay = self.stats_layout
        _clear(lay)
        p = self.profile()
        totals = self.ctx.store.training_totals(p.id)
        tot = QHBoxLayout()
        tot.setSpacing(10)
        for label, value in ((t("stats.candles"), f"{totals['candles']:,}".replace(",", " ")), (t("stats.hours"), f"{totals['hours']:.2f}".replace(".", ",") + " h"),
                             (t("stats.runs"), str(totals["runs"]))):
            tile = Tile(label, value)
            tile.setMinimumWidth(170)
            tot.addWidget(tile)
        tot.addStretch(1)
        lay.addLayout(tot)
        lay.addWidget(_lbl(t("stats.note"), theme.DIM, 11))
        runs = self.ctx.store.training_runs(p.id)
        if not runs:
            lay.addWidget(_lbl(t("stats.empty"), theme.MUTED, 13))
            lay.addStretch(1)
            return
        symbol = self.selected_symbol or runs[0]["symbol"]
        sdir = p.studies_dir() / symbol
        stats = compact_stats(sdir)
        lay.addWidget(_lbl(f"{t('stats.last_study')} · {symbol}", theme.TEXT, 15, bold=True))
        if stats:
            status = str(stats.get("status", ""))
            lay.addWidget(_lbl(STUDY_TEXT.get(status, status).capitalize() + f"  —  {stats['criteria_passed']} / {stats['criteria_total']} {t('stats.criteria').lower()}", theme.MUTED, 13))
            if stats.get("failed"):
                lay.addWidget(_lbl("Non satisfaits : " + " ; ".join(stats["failed"]), theme.WARN, 12))
            grid = QGridLayout()
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(8)
            for i, x in enumerate(stats.get("tiles", [])):
                grid.addWidget(Tile(x["label"], x["value"], x["level"], x.get("hint", "")), i // 2, i % 2)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)
            lay.addLayout(grid)
            charts = study_charts(sdir)
            if charts:
                lay.addWidget(_lbl(t("stats.charts"), theme.TEXT, 14, bold=True))
                lay.addWidget(chart_block(charts, columns=2))
        lay.addWidget(_lbl(t("stats.history"), theme.TEXT, 14, bold=True))
        tbl = _table(["Date", "Symbole", "Durée", "Chandelles", "Statut"])
        tbl.setRowCount(len(runs))
        for r, run in enumerate(runs):
            when = datetime.fromisoformat(run["started_at"]).astimezone().strftime("%d/%m/%Y %H:%M")
            for c, txt in enumerate([when, run["symbol"], human_duration(run["seconds"]), f"{run['n_bars']:,}".replace(",", " "), STUDY_TEXT.get(run["status"], run["status"])]):
                tbl.setItem(r, c, QTableWidgetItem(txt))
        tbl.setMinimumHeight(min(260, 40 + 30 * len(runs)))
        lay.addWidget(tbl)
        lay.addStretch(1)
