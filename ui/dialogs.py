import os
"""
Dialog utilitas antarmuka SyncLingo:
1. BackupManagerDialog (Manajer Backup & pemulihan file asli)
2. CacheViewerDialog (Manajer Cache terjemahan lokal JSON)
3. SettingsDialog (Pengaturan GPU CUDA/CPU, API Terjemahan & Circuit Breaker)
4. ModeGuideDialog (Panduan ringkas perbandingan Repair Drift, Force Re-align, & Force Regenerate)
5. BatchSummaryDialog (Ringkasan selesai proses massal + Pilih Ulang Gagal + Ekspor Log Gagal)
"""

from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.backup_manager import BackupManager
from ..core.gpu_aligner import GPUForcedAligner, get_gpu_hardware_info
from ..core.translator import ALL_PROVIDER_ORDER, MultiProviderTranslator
from .formatters import format_duration_human
from .i18n import get_language, tr


class ModeGuideDialog(QDialog):
    """Dialog panduan ringkas (dipicu tombol ?) membandingkan fitur inti."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle(tr("guide_title"))
        self.resize(700, 340)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(tr("guide_intro"))
        intro.setStyleSheet("color: #CFD8DC; font-size: 13px; font-weight: 600;")
        layout.addWidget(intro)

        table = QTableWidget(3, 3)
        table.setHorizontalHeaderLabels(
            [tr("guide_col_action"), tr("guide_col_when"), tr("guide_col_effect")]
        )
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setWordWrap(True)

        rows = [
            (tr("guide_repair_name"), tr("guide_repair_when"), tr("guide_repair_effect")),
            (tr("guide_realign_name"), tr("guide_realign_when"), tr("guide_realign_effect")),
            (tr("guide_regen_name"), tr("guide_regen_when"), tr("guide_regen_effect")),
        ]
        for r, (name, when, effect) in enumerate(rows):
            it_name = QTableWidgetItem(name)
            it_name.setForeground(Qt.GlobalColor.cyan)
            table.setItem(r, 0, it_name)
            table.setItem(r, 1, QTableWidgetItem(when))
            table.setItem(r, 2, QTableWidgetItem(effect))
        table.resizeRowsToContents()
        layout.addWidget(table, 1)

        note = QLabel(tr("guide_note_models"))
        note.setWordWrap(True)
        note.setTextFormat(Qt.TextFormat.RichText)
        note.setStyleSheet(
            "background-color: #17222D; border: 1px solid #264861; border-radius: 6px; padding: 8px 10px; color: #CFD8DC; font-size: 11px;"
        )
        layout.addWidget(note)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_close = QPushButton(tr("btn_close"))
        btn_close.setObjectName("PrimaryButton")
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)


class BackupManagerDialog(QDialog):
    """Dialog untuk meninjau dan memulihkan file asli dari folder backup."""

    def __init__(
        self,
        backup_manager: BackupManager,
        base_folder: str,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.backup_manager = backup_manager
        self.base_folder = base_folder
        self.restored_count = 0

        self.setWindowTitle(f"{tr('btn_backup_mgr').strip()} ({self.backup_manager.backup_dirname})")
        self.resize(780, 480)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        info = QLabel(f"<b>{self.backup_manager.get_backup_root(base_folder)}</b>")
        info.setStyleSheet("color: #BDC3C7; font-size: 12px;")
        layout.addWidget(info)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            [tr("col_name"), "Path", "Size", "Modified"]
        )
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table)

        btn_row = QHBoxLayout()
        btn_restore_sel = QPushButton(tr("ctx_restore"))
        btn_restore_sel.setObjectName("PrimaryButton")
        btn_restore_sel.clicked.connect(self._restore_selected)
        btn_row.addWidget(btn_restore_sel)

        btn_restore_all = QPushButton("Restore All")
        btn_restore_all.setStyleSheet(
            "background-color: #3B2E14; color: #F6B93B; border: 1px solid #F6B93B; font-weight: 600; padding: 6px 14px; border-radius: 6px;"
        )
        btn_restore_all.clicked.connect(self._restore_all)
        btn_row.addWidget(btn_restore_all)

        btn_row.addStretch()
        btn_close = QPushButton(tr("btn_close"))
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

        self._load_items()

    def _load_items(self) -> None:
        self._items = self.backup_manager.list_backups(self.base_folder)
        self.table.setRowCount(len(self._items))
        for row, item in enumerate(self._items):
            self.table.setItem(row, 0, QTableWidgetItem(item["filename"]))
            self.table.setItem(row, 1, QTableWidgetItem(item["relative_path"]))
            self.table.setItem(row, 2, QTableWidgetItem(item["size_kb"]))
            self.table.setItem(row, 3, QTableWidgetItem(item["modified"]))

    def _restore_selected(self) -> None:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()})
        if not rows:
            return
        count = 0
        for r in rows:
            item = self._items[r]
            if self.backup_manager.restore_file(item["original_path"], self.base_folder):
                count += 1
        self.restored_count += count
        QMessageBox.information(self, "Backup", f"{count} file restored.")

    def _restore_all(self) -> None:
        if not self._items:
            return
        ans = QMessageBox.question(
            self,
            "Restore All",
            f"Restore all {len(self._items)} files from backup?",
        )
        if ans == QMessageBox.StandardButton.Yes:
            count = self.backup_manager.restore_all(self.base_folder)
            self.restored_count += count
            QMessageBox.information(self, "Backup", f"{count} file restored.")


class CacheViewerDialog(QDialog):
    """Dialog untuk melihat, mencari, mengedit, dan menghapus entri terjemah_cache.json."""

    def __init__(self, translator: MultiProviderTranslator, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.translator = translator
        self.setWindowTitle(tr("btn_cache_mgr").strip())
        self.resize(820, 500)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        top = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText(tr("filter_placeholder"))
        self.search_input.textChanged.connect(self._populate_table)
        top.addWidget(self.search_input)

        self.count_lbl = QLabel()
        self.count_lbl.setStyleSheet("color: #1ABC9C; font-weight: 600;")
        top.addWidget(self.count_lbl)
        layout.addLayout(top)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Source", "Translation"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemChanged.connect(self._on_item_edited)
        layout.addWidget(self.table)

        btn_row = QHBoxLayout()
        btn_del = QPushButton("Delete Selected")
        btn_del.clicked.connect(self._delete_selected)
        btn_row.addWidget(btn_del)

        btn_clear = QPushButton("Clear All")
        btn_clear.setStyleSheet("color: #E74C3C;")
        btn_clear.clicked.connect(self._clear_all)
        btn_row.addWidget(btn_clear)

        btn_row.addStretch()
        btn_close = QPushButton(tr("btn_close"))
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

        self._loading = False
        self._populate_table()

    def _populate_table(self) -> None:
        self._loading = True
        q = self.search_input.text().strip().lower()
        items = [
            (k, v)
            for k, v in self.translator.cache.items()
            if not q or q in k.lower() or q in v.lower()
        ]
        self.count_lbl.setText(f"{len(items)} / {len(self.translator.cache)}")
        self.table.setRowCount(len(items))

        for row, (k, v) in enumerate(items):
            item_k = QTableWidgetItem(k)
            item_k.setFlags(item_k.flags() & ~Qt.ItemFlag.ItemIsEditable)
            item_v = QTableWidgetItem(v)
            self.table.setItem(row, 0, item_k)
            self.table.setItem(row, 1, item_v)
        self._loading = False

    def _on_item_edited(self, item: QTableWidgetItem) -> None:
        if self._loading or item.column() != 1:
            return
        key_item = self.table.item(item.row(), 0)
        if key_item:
            self.translator.update_entry(key_item.text(), item.text().strip())

    def _delete_selected(self) -> None:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            key_item = self.table.item(r, 0)
            if key_item:
                self.translator.delete_entry(key_item.text())
        self._populate_table()

    def _clear_all(self) -> None:
        ans = QMessageBox.question(self, "Cache", "Clear all local translation cache entries?")
        if ans == QMessageBox.StandardButton.Yes:
            self.translator.clear_cache()
            self._populate_table()


class SettingsDialog(QDialog):
    """Dialog pengaturan perangkat GPU/CPU, ambang drift, dan status Circuit Breaker API."""

    def __init__(
        self,
        translator: MultiProviderTranslator,
        aligner: GPUForcedAligner,
        current_device: str,
        audio_player_cmd: str = "default",
        video_player_cmd: str = "default",
        desktop_notifications: bool = True,
        opensubtitles_api_key: str = "",
        focus_opensubtitles_key: bool = False,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.translator = translator
        self.aligner = aligner
        self.selected_device = current_device
        self.audio_player_cmd = audio_player_cmd or "default"
        self.video_player_cmd = video_player_cmd or "default"
        self.desktop_notifications = bool(desktop_notifications)
        self.opensubtitles_api_key = (opensubtitles_api_key or "").strip()

        self.setWindowTitle(tr("btn_settings").strip())
        self.resize(640, 560)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        gpu_group = QGroupBox("GPU CUDA / PyTorch")
        gpu_form = QFormLayout(gpu_group)

        cuda_ok, gpu_name = get_gpu_hardware_info(allow_torch_import=False)
        lbl_hw = QLabel(f"{'CUDA' if cuda_ok else 'CPU'} — {gpu_name}")
        lbl_hw.setStyleSheet(f"color: {'#1ABC9C' if cuda_ok else '#F6B93B'}; font-weight: 600;")
        gpu_form.addRow("Hardware:", lbl_hw)

        self.combo_device = QComboBox()
        self.combo_device.addItems(["auto", "cuda", "cpu"])
        self.combo_device.setCurrentText(current_device)
        self.combo_device.setToolTip(
            "Auto: pilih CUDA bila tersedia, lalu fallback CPU. CUDA: hasil tercepat untuk GPU NVIDIA. CPU: kompatibel tapi lebih lambat."
        )
        gpu_form.addRow("Target:", self.combo_device)

        self.spin_drift = QDoubleSpinBox()
        self.spin_drift.setRange(0.5, 10.0)
        self.spin_drift.setSingleStep(0.5)
        self.spin_drift.setSuffix(" s")
        self.spin_drift.setValue(self.aligner.drift_threshold)
        self.spin_drift.setToolTip(
            "Rekomendasi: 2.5 detik. Naikkan untuk hasil karaoke lepas, turunkan untuk sinkronisasi ketat."
        )
        gpu_form.addRow("Drift Threshold:", self.spin_drift)
        layout.addWidget(gpu_group)

        api_group = QGroupBox("API & Circuit Breaker")
        api_layout = QVBoxLayout(api_group)

        form_api = QFormLayout()
        self.combo_provider = QComboBox()
        self.combo_provider.addItem(tr("api_auto"), "auto")
        for p in ALL_PROVIDER_ORDER:
            self.combo_provider.addItem(p, p)
        idx_p = self.combo_provider.findData(self.translator.preferred_provider)
        if idx_p >= 0:
            self.combo_provider.setCurrentIndex(idx_p)
        form_api.addRow("Provider:", self.combo_provider)

        self.input_email = QLineEdit(self.translator.email_mymemory)
        form_api.addRow("MyMemory Email:", self.input_email)

        self.input_opensubtitles_key = QLineEdit(self.opensubtitles_api_key)
        self.input_opensubtitles_key.setEchoMode(QLineEdit.EchoMode.PasswordEchoOnEdit)
        self.input_opensubtitles_key.setPlaceholderText(tr("settings_os_key_placeholder"))
        self.input_opensubtitles_key.setToolTip(tr("settings_os_key_tip"))
        form_api.addRow(tr("settings_os_key_label"), self.input_opensubtitles_key)

        self.lbl_os_key_status = QLabel()
        self.lbl_os_key_status.setWordWrap(True)
        self.lbl_os_key_status.setStyleSheet("font-size: 11px;")
        form_api.addRow("", self.lbl_os_key_status)

        lbl_os_link = QLabel(tr("settings_os_key_link"))
        lbl_os_link.setOpenExternalLinks(True)
        lbl_os_link.setStyleSheet("font-size: 11px; color: #9BA5B4;")
        form_api.addRow("", lbl_os_link)

        self.input_opensubtitles_key.textChanged.connect(self._update_os_key_status)
        self._update_os_key_status(self.opensubtitles_api_key)
        api_layout.addLayout(form_api)

        self.status_table = QTableWidget(0, 3)
        self.status_table.setHorizontalHeaderLabels(["Provider", "Status", "Detail"])
        self.status_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.status_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.status_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.status_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.status_table.setMaximumHeight(165)
        api_layout.addWidget(self.status_table)

        btn_reset_cb = QPushButton("Reset Circuit Breaker")
        btn_reset_cb.clicked.connect(self._reset_breakers)
        api_layout.addWidget(btn_reset_cb)

        layout.addWidget(api_group)

        player_group = QGroupBox(tr("settings_player_group"))
        player_form = QFormLayout(player_group)

        self.combo_audio_player = QComboBox()
        self.combo_audio_player.setEditable(True)
        self.combo_audio_player.addItems(["default", "fooyin", "vlc", "audacious", "mpv"])
        self.combo_audio_player.setCurrentText(self.audio_player_cmd)
        self.combo_audio_player.setToolTip(tr("settings_audio_player_tip"))
        player_form.addRow(tr("settings_audio_player"), self.combo_audio_player)

        self.combo_video_player = QComboBox()
        self.combo_video_player.setEditable(True)
        self.combo_video_player.addItems(["default", "mpv", "vlc", "celluloid", "haruna"])
        self.combo_video_player.setCurrentText(self.video_player_cmd)
        self.combo_video_player.setToolTip(tr("settings_video_player_tip"))
        player_form.addRow(tr("settings_video_player"), self.combo_video_player)

        self.chk_desktop_notif = QCheckBox(tr("settings_desktop_notif"))
        self.chk_desktop_notif.setChecked(self.desktop_notifications)
        player_form.addRow("", self.chk_desktop_notif)
        layout.addWidget(player_group)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_save = QPushButton("Save")
        btn_save.setObjectName("PrimaryButton")
        btn_save.clicked.connect(self._save)
        btn_row.addWidget(btn_save)
        layout.addLayout(btn_row)

        self._refresh_provider_table()
        if focus_opensubtitles_key:
            self.input_opensubtitles_key.setFocus()

    def _refresh_provider_table(self) -> None:
        rows = self.translator.get_provider_statuses()
        self.status_table.setRowCount(len(rows))
        for r, item in enumerate(rows):
            self.status_table.setItem(r, 0, QTableWidgetItem(item["name"]))
            st_item = QTableWidgetItem(item["status"])
            st_item.setForeground(
                Qt.GlobalColor.green if item["active"] == "1" else Qt.GlobalColor.yellow
            )
            self.status_table.setItem(r, 1, st_item)
            self.status_table.setItem(r, 2, QTableWidgetItem(item["reason"]))

    def _update_os_key_status(self, current_text: str) -> None:
        key_val = (current_text or "").strip()
        if key_val:
            self.lbl_os_key_status.setText(tr("settings_os_key_status_saved"))
            self.lbl_os_key_status.setStyleSheet("font-size: 11px; color: #1ABC9C;")
        elif os.environ.get("OPENSUBTITLES_API_KEY", "").strip():
            self.lbl_os_key_status.setText(tr("settings_os_key_status_env"))
            self.lbl_os_key_status.setStyleSheet("font-size: 11px; color: #4ECDC4;")
        else:
            self.lbl_os_key_status.setText(tr("settings_os_key_status_empty"))
            self.lbl_os_key_status.setStyleSheet("font-size: 11px; color: #F6B93B;")

    def _reset_breakers(self) -> None:
        self.translator.reset_cooldowns()
        self._refresh_provider_table()

    def _save(self) -> None:
        self.selected_device = self.combo_device.currentText()
        self.aligner.drift_threshold = self.spin_drift.value()
        self.translator.set_preferred_provider(self.combo_provider.currentData())
        self.translator.email_mymemory = self.input_email.text().strip()
        self.opensubtitles_api_key = self.input_opensubtitles_key.text().strip()
        self.audio_player_cmd = self.combo_audio_player.currentText().strip() or "default"
        self.video_player_cmd = self.combo_video_player.currentText().strip() or "default"
        self.desktop_notifications = self.chk_desktop_notif.isChecked()
        self.accept()


class BatchSummaryDialog(QDialog):
    """Dialog ringkasan hasil selesai pemrosesan massal dengan aksi Pilih Ulang Gagal & Ekspor Log."""

    def __init__(
        self,
        total: int,
        sukses: int,
        digenerate: int,
        dilewati: int,
        gagal: int,
        elapsed: float,
        alasan_gagal: List[str],
        parent: Optional[QWidget] = None,
        fallback_lines: int = 0,
    ):
        super().__init__(parent)
        self._alasan_gagal = list(alasan_gagal)
        self.reselect_failed_requested = False

        self.setWindowTitle(tr("summary_title"))
        self.resize(640, 440 if alasan_gagal else 260)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        header_lbl = QLabel(tr("summary_header"))
        header_lbl.setStyleSheet("color: #CFD8DC; font-size: 13px; font-weight: 600;")
        layout.addWidget(header_lbl)

        grid = QGridLayout()
        grid.setSpacing(10)

        kpis = [
            (tr("kpi_total"), str(total), "#EFF0F1"),
            (tr("kpi_success"), str(sukses), "#1ABC9C"),
            (tr("kpi_regen"), str(digenerate), "#3DAEE9"),
            (tr("kpi_skipped"), str(dilewati), "#F6B93B"),
            (tr("kpi_failed"), str(gagal), "#E74C3C" if gagal > 0 else "#9AA5B1"),
            (tr("kpi_time"), format_duration_human(elapsed, get_language()), "#EFF0F1"),
        ]
        for idx, (label, val, color) in enumerate(kpis):
            card = QFrame()
            card.setObjectName("CardFrame")
            card_ly = QVBoxLayout(card)
            card_ly.setContentsMargins(12, 10, 12, 10)
            card_ly.setSpacing(2)

            lbl_val = QLabel(val)
            lbl_val.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl_val.setStyleSheet(f"color: {color}; font-size: 20px; font-weight: 700;")
            card_ly.addWidget(lbl_val)

            lbl_name = QLabel(label)
            lbl_name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl_name.setStyleSheet("color: #8C9BA5; font-size: 11px;")
            card_ly.addWidget(lbl_name)

            grid.addWidget(card, idx // 3, idx % 3)

        layout.addLayout(grid)

        if fallback_lines > 0:
            fallback_lbl = QLabel(tr("summary_fallback_lines", count=fallback_lines))
            fallback_lbl.setStyleSheet("color: #F6B93B; font-size: 12px;")
            layout.addWidget(fallback_lbl)

        if alasan_gagal:
            err_lbl = QLabel(tr("summary_err_label"))
            err_lbl.setStyleSheet("color: #E74C3C; font-weight: 700; font-size: 12px;")
            layout.addWidget(err_lbl)

            err_table = QTableWidget(len(alasan_gagal), 2)
            err_table.setHorizontalHeaderLabels(
                [tr("summary_err_col_file"), tr("summary_err_col_reason")]
            )
            err_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            err_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
            err_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            err_table.verticalHeader().setVisible(False)
            for r, entry in enumerate(alasan_gagal):
                if ":" in entry:
                    fname, reason = entry.split(":", 1)
                else:
                    fname, reason = "-", entry
                err_table.setItem(r, 0, QTableWidgetItem(fname.strip()))
                err_table.setItem(r, 1, QTableWidgetItem(reason.strip()))
            layout.addWidget(err_table, 1)

        btn_row = QHBoxLayout()
        if alasan_gagal:
            btn_export = QPushButton(tr("btn_export_log"))
            btn_export.setToolTip(tr("btn_export_log_tip"))
            btn_export.clicked.connect(self._export_failure_log)
            btn_row.addWidget(btn_export)

            btn_retry = QPushButton(tr("btn_reselect_failed"))
            btn_retry.setObjectName("WarningButton")
            btn_retry.setToolTip(tr("btn_reselect_failed_tip"))
            btn_retry.clicked.connect(self._on_reselect_failed)
            btn_row.addWidget(btn_retry)

        btn_row.addStretch()
        btn_ok = QPushButton(tr("btn_close_summary"))
        btn_ok.setObjectName("PrimaryButton")
        btn_ok.clicked.connect(self.accept)
        btn_row.addWidget(btn_ok)
        layout.addLayout(btn_row)

    def _on_reselect_failed(self) -> None:
        self.reselect_failed_requested = True
        self.accept()

    def _export_failure_log(self) -> None:
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            tr("btn_export_log"),
            "synclingo_failed_log.txt",
            "Text Files (*.txt);;All Files (*)",
        )
        if not save_path:
            return
        try:
            with open(save_path, "w", encoding="utf-8") as f:
                f.write("\n".join(self._alasan_gagal) + "\n")
            QMessageBox.information(
                self,
                tr("export_saved_title"),
                tr("export_saved_body", path=save_path),
            )
        except OSError as exc:
            QMessageBox.warning(self, "Error", str(exc))



class QuickDoctorDialog(QDialog):
    """Dialog diagnostik cepat untuk memeriksa kesiapan runtime SyncLingo."""

    def __init__(
        self,
        *,
        opensubtitles_enabled: bool = False,
        opensubtitles_api_key: str = "",
        online_lyrics_enabled: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        from ..core.diagnostics import run_quick_doctor

        self._run_checks = lambda: run_quick_doctor(
            opensubtitles_enabled=opensubtitles_enabled,
            opensubtitles_api_key=opensubtitles_api_key,
            online_lyrics_enabled=online_lyrics_enabled,
        )
        self.setWindowTitle(tr("dlg_doctor_title"))
        self.resize(580, 360)

        layout = QVBoxLayout(self)
        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["Komponen", "Status", "Detail"])
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self._table)

        btn_row = QHBoxLayout()
        btn_refresh = QPushButton(tr("dlg_doctor_refresh"))
        btn_refresh.clicked.connect(self._populate)
        btn_close = QPushButton(tr("btn_close"))
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_refresh)
        btn_row.addStretch()
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

        self._populate()

    def _populate(self) -> None:
        checks = self._run_checks()
        self._table.setRowCount(len(checks))
        status_labels = {
            "ok": ("OK", "#2ECC71"),
            "warn": ("WARN", "#F6B93B"),
            "error": ("ERROR", "#E74C3C"),
        }
        for row, chk in enumerate(checks):
            label_item = QTableWidgetItem(tr(chk.label_key))
            st_text, st_color = status_labels.get(chk.status, ("?", "#9AA5B1"))
            st_item = QTableWidgetItem(st_text)
            st_item.setForeground(QColor(st_color))
            detail_item = QTableWidgetItem(chk.detail)
            self._table.setItem(row, 0, label_item)
            self._table.setItem(row, 1, st_item)
            self._table.setItem(row, 2, detail_item)
        self._table.resizeColumnsToContents()
        self._table.horizontalHeader().setStretchLastSection(True)
