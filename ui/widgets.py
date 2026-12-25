"""
Komponen antarmuka kustom bergaya KDE Plasma Breeze Dark:
- ToggleSwitch (sakelar animasi halus)
- StatusBadge (lencana status ringkas dengan dukungan i18n ID <-> EN)
- ModelBadgeButton (badge model AI per baris yang dapat diklik untuk override manual)
- FilterChipBar (chip filter cepat: Semua, Siap Generate, Perlu Cek / Halusinasi, Sudah Rapi)
- LivePreviewPanel (tab Pratinjau + tab Diff Sebelum vs Sesudah + pemutar uji audio 5 detik)
- ConsoleLogWidget (log terminal real-time non-blocking)
"""

import difflib
import os
import re
import shutil
import subprocess
from datetime import datetime
from typing import Dict, Optional

from ..core.gpu_aligner import clean_external_process_env

from PySide6.QtCore import (
    QEasingCurve,
    Property,
    QPropertyAnimation,
    QRectF,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QPainter,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..core.backup_manager import BackupManager, decode_text_bytes
from .i18n import tr, tr_status
from .icons import get_ui_icon

QAudioOutput = None
QMediaPlayer = None


def _make_monospace_font(point_size: int = 10) -> QFont:
    """Membuat font monospace dengan fallback yang dikenali Qt6."""
    mono = QFont()
    mono.setFamilies(
        ["JetBrains Mono", "Fira Code", "Noto Sans Mono", "DejaVu Sans Mono", "monospace"]
    )
    mono.setPointSize(point_size)
    mono.setStyleHint(QFont.StyleHint.Monospace)
    return mono


class ToggleSwitch(QCheckBox):
    """Sakelar toggle modern bergaya KDE Plasma dengan animasi posisi halus."""

    def __init__(
        self,
        text: str = "",
        checked: bool = True,
        accent_color: str = "#3DAEE9",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(text, parent)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._accent = QColor(accent_color)
        self._thumb_pos = 1.0 if checked else 0.0

        self._anim = QPropertyAnimation(self, b"thumbPos", self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._start_anim)

    def get_thumb_pos(self) -> float:
        return self._thumb_pos

    def set_thumb_pos(self, value: float) -> None:
        self._thumb_pos = value
        self.update()

    thumbPos = Property(float, get_thumb_pos, set_thumb_pos)

    def _start_anim(self, checked: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._thumb_pos)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def sizeHint(self):
        base = super().sizeHint()
        return base.expandedTo(base.__class__(base.width() + 26, max(24, base.height())))

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        track_w = 38
        track_h = 20
        y_center = (self.height() - track_h) / 2.0
        track_rect = QRectF(0, y_center, track_w, track_h)

        if self.isChecked():
            bg_color = self._accent if self.isEnabled() else QColor("#2D566B")
            border_color = bg_color
        else:
            bg_color = QColor("#262D36")
            border_color = QColor("#3E4854")

        painter.setPen(border_color)
        painter.setBrush(bg_color)
        painter.drawRoundedRect(track_rect, track_h / 2.0, track_h / 2.0)

        thumb_d = 14.0
        x_min = 3.0
        x_max = track_w - thumb_d - 3.0
        x_pos = x_min + (x_max - x_min) * self._thumb_pos
        thumb_rect = QRectF(x_pos, y_center + 3.0, thumb_d, thumb_d)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#EFF0F1"))
        painter.drawEllipse(thumb_rect)

        if self.text():
            painter.setPen(QColor("#EFF0F1" if self.isEnabled() else "#7F8C8D"))
            text_rect = QRectF(track_w + 8, 0, self.width() - track_w - 8, self.height())
            painter.drawText(
                text_rect,
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self.text(),
            )


class StatusBadge(QLabel):
    """Lencana status pill ringkas dan berwarna dengan dukungan i18n."""

    PALETTE = {
        "Optimal": ("#133832", "#1ABC9C", "#1ABC9C"),
        "GPU Aligned": ("#133832", "#1ABC9C", "#1ABC9C"),
        "Perlu Repair": ("#3B2E14", "#F6B93B", "#F6B93B"),
        "Needs Repair": ("#3B2E14", "#F6B93B", "#F6B93B"),
        "Perlu Cek": ("#3D2418", "#F39C12", "#F39C12"),
        "Needs Check": ("#3D2418", "#F39C12", "#F39C12"),
        "Memproses...": ("#163244", "#3DAEE9", "#3DAEE9"),
        "Processing...": ("#163244", "#3DAEE9", "#3DAEE9"),
        "Siap Ekstrak": ("#163244", "#3DAEE9", "#3DAEE9"),
        "Ready to Extract": ("#163244", "#3DAEE9", "#3DAEE9"),
        "Belum Diproses": ("#232A32", "#9AA5B1", "#3A4450"),
        "Unprocessed": ("#232A32", "#9AA5B1", "#3A4450"),
        "Dilewati": ("#232A32", "#9AA5B1", "#3A4450"),
        "Skipped": ("#232A32", "#9AA5B1", "#3A4450"),
        "Tanpa Subtitle": ("#381C20", "#E74C3C", "#E74C3C"),
        "No Subtitle": ("#381C20", "#E74C3C", "#E74C3C"),
        "Belum Ada Teks (Siap Generate)": ("#3B2E14", "#F6B93B", "#F6B93B"),
        "Siap Generate": ("#3B2E14", "#F6B93B", "#F6B93B"),
        "Ready to Generate": ("#3B2E14", "#F6B93B", "#F6B93B"),
        "Generated oleh Whisper": ("#133832", "#1ABC9C", "#1ABC9C"),
        "Generated": ("#133832", "#1ABC9C", "#1ABC9C"),
        "Di-generate Ulang": ("#163244", "#3DAEE9", "#3DAEE9"),
        "Regenerated": ("#163244", "#3DAEE9", "#3DAEE9"),
        "Instrumental": ("#232A32", "#A3B1C6", "#5C6773"),
        "Gagal": ("#381C20", "#E74C3C", "#E74C3C"),
        "Failed": ("#381C20", "#E74C3C", "#E74C3C"),
    }

    def __init__(self, status: str = "Belum Diproses", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._raw_status = status
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_status(status)

    def set_status(self, status: str) -> None:
        self._raw_status = status
        display = tr_status(status)
        self.setText(display)
        bg, fg, border = self.PALETTE.get(
            status,
            self.PALETTE.get(display, ("#232A32", "#BDC3C7", "#3A4450")),
        )
        self.setStyleSheet(
            f"""
            QLabel {{
                background-color: {bg};
                color: {fg};
                border: 1px solid {border};
                border-radius: 10px;
                padding: 2px 9px;
                font-size: 11px;
                font-weight: 600;
            }}
            """
        )

    def retranslate(self) -> None:
        self.set_status(self._raw_status)


class ModelBadgeButton(QPushButton):
    """Badge model AI interaktif per baris ('Auto: small', 'Auto: turbo', atau override manual)."""

    override_changed = Signal(str)  # "", "small", atau "large-v3-turbo"

    def __init__(
        self,
        recommended_model: str,
        reason: str = "",
        override_model: str = "",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setObjectName("ModelBadgeButton")
        self._recommended = recommended_model or "small"
        self._reason = reason
        self._override = override_model
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(self._open_menu)
        self.refresh()

    def _short_name(self, model: str) -> str:
        return "turbo" if "turbo" in model else "small"

    def set_state(self, recommended: str, reason: str, override: str) -> None:
        self._recommended = recommended or "small"
        self._reason = reason
        self._override = override
        self.refresh()

    def refresh(self) -> None:
        if self._override == "skip":
            self.setText("⊘ Skip")
            bg, fg, border = "#232A32", "#7F8C8D", "#3E4854"
            self.setToolTip(tr("skip_override_label"))
        elif self._override in ("small", "large-v3-turbo"):
            short = self._short_name(self._override)
            self.setText(f"★ {short}")
            bg, fg, border = "#3B2E14", "#F6B93B", "#F6B93B"
            self.setToolTip(tr("model_override_tip", model=self._override))
        else:
            short = self._short_name(self._recommended)
            self.setText(f"Auto: {short}")
            if short == "turbo":
                bg, fg, border = "#2A1F3D", "#C39BD3", "#8E44AD"
            else:
                bg, fg, border = "#163244", "#3DAEE9", "#2E7DA6"
            self.setToolTip(tr("model_badge_tip", reason=self._reason or "-"))

        self.setStyleSheet(
            f"""
            QPushButton#ModelBadgeButton {{
                background-color: {bg};
                color: {fg};
                border: 1px solid {border};
                border-radius: 10px;
                padding: 2px 8px;
                font-size: 11px;
                font-weight: 600;
            }}
            QPushButton#ModelBadgeButton:hover {{
                border-color: #EFF0F1;
            }}
            """
        )

    def _open_menu(self) -> None:
        menu = QMenu(self)
        act_auto = menu.addAction(f"Auto ({self._short_name(self._recommended)})")
        act_small = menu.addAction("small (int8_float16)")
        act_turbo = menu.addAction("large-v3-turbo (int8_float16)")
        menu.addSeparator()
        act_skip = menu.addAction(tr("skip_override_label"))

        for act, val in ((act_auto, ""), (act_small, "small"), (act_turbo, "large-v3-turbo"), (act_skip, "skip")):
            act.setCheckable(True)
            act.setChecked(self._override == val)

        chosen = menu.exec(self.mapToGlobal(self.rect().bottomLeft()))
        if chosen == act_auto:
            self._override = ""
        elif chosen == act_small:
            self._override = "small"
        elif chosen == act_turbo:
            self._override = "large-v3-turbo"
        elif chosen == act_skip:
            self._override = "skip"
        else:
            return
        self.refresh()
        self.override_changed.emit(self._override)


class FilterChipBar(QWidget):
    """Bar chip filter cepat di atas tabel antrean."""

    chip_selected = Signal(str)  # 'all' | 'ready' | 'check' | 'clean'

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._active = "all"
        self._counts: Dict[str, int] = {"all": 0, "ready": 0, "check": 0, "clean": 0}

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._buttons: Dict[str, QPushButton] = {}
        for key in ("all", "ready", "check", "clean"):
            btn = QPushButton()
            btn.setObjectName("FilterChip")
            btn.setCheckable(True)
            btn.setChecked(key == "all")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _chk, k=key: self._select_chip(k))
            self._buttons[key] = btn
            layout.addWidget(btn)

        layout.addStretch()
        self.retranslate()

    @property
    def active_chip(self) -> str:
        return self._active

    def set_counts(self, counts: Dict[str, int]) -> None:
        self._counts = dict(counts)
        self.retranslate()

    def _select_chip(self, key: str) -> None:
        self._active = key
        for k, btn in self._buttons.items():
            btn.setChecked(k == key)
        self.chip_selected.emit(key)

    def retranslate(self) -> None:
        self._buttons["all"].setText(tr("chip_all", n=self._counts.get("all", 0)))
        self._buttons["all"].setToolTip(tr("chip_all_tip"))
        self._buttons["ready"].setText(tr("chip_ready", n=self._counts.get("ready", 0)))
        self._buttons["ready"].setToolTip(tr("chip_ready_tip"))
        self._buttons["check"].setText(tr("chip_check", n=self._counts.get("check", 0)))
        self._buttons["check"].setToolTip(tr("chip_check_tip"))
        self._buttons["clean"].setText(tr("chip_clean", n=self._counts.get("clean", 0)))
        self._buttons["clean"].setToolTip(tr("chip_clean_tip"))


class LyricSyntaxHighlighter(QSyntaxHighlighter):
    """Pewarnaan sintaksis timestamp [mm:ss.xx], <mm:ss.xx>, dan terjemahan (...) di Live Preview."""

    def __init__(self, parent):
        super().__init__(parent)
        self.fmt_line_ts = QTextCharFormat()
        self.fmt_line_ts.setForeground(QColor("#3DAEE9"))
        self.fmt_line_ts.setFontWeight(QFont.Weight.Bold)

        self.fmt_word_ts = QTextCharFormat()
        self.fmt_word_ts.setForeground(QColor("#F6B93B"))

        self.fmt_translation = QTextCharFormat()
        self.fmt_translation.setForeground(QColor("#1ABC9C"))

        self.fmt_meta = QTextCharFormat()
        self.fmt_meta.setForeground(QColor("#7F8C8D"))

    def highlightBlock(self, text: str) -> None:
        for m in re.finditer(r"\[\d{2}:\d{2}\.\d{2,3}\]|\d{2}:\d{2}:\d{2}[,\.]\d{3}", text):
            self.setFormat(m.start(), m.end() - m.start(), self.fmt_line_ts)

        for m in re.finditer(r"<\d{2}:\d{2}\.\d{2,3}>", text):
            self.setFormat(m.start(), m.end() - m.start(), self.fmt_word_ts)

        for m in re.finditer(r"\([^()\n]+\)", text):
            self.setFormat(m.start(), m.end() - m.start(), self.fmt_translation)

        if text.startswith("[") and not re.match(r"^\[\d{2}:", text):
            self.setFormat(0, len(text), self.fmt_meta)


class DiffSyntaxHighlighter(QSyntaxHighlighter):
    """Pewarnaan baris diff merah (lama) vs hijau (baru)."""

    def __init__(self, parent):
        super().__init__(parent)
        self.fmt_add = QTextCharFormat()
        self.fmt_add.setForeground(QColor("#1ABC9C"))

        self.fmt_del = QTextCharFormat()
        self.fmt_del.setForeground(QColor("#E74C3C"))

        self.fmt_hunk = QTextCharFormat()
        self.fmt_hunk.setForeground(QColor("#3DAEE9"))
        self.fmt_hunk.setFontWeight(QFont.Weight.Bold)

    def highlightBlock(self, text: str) -> None:
        if text.startswith("@@"):
            self.setFormat(0, len(text), self.fmt_hunk)
        elif text.startswith("+") and not text.startswith("+++"):
            self.setFormat(0, len(text), self.fmt_add)
        elif text.startswith("-") and not text.startswith("---"):
            self.setFormat(0, len(text), self.fmt_del)


class LivePreviewPanel(QFrame):
    """Panel pratinjau hasil langsung dengan tab Pratinjau & Diff + pemutar uji audio 5 detik."""

    preview_log = Signal(str)
    open_player_requested = Signal(str, str)  # (media_path, text_path)
    PREVIEW_TEXT_EXTENSIONS = (".lrc", ".srt", ".ass", ".vtt", ".txt")
    MAX_PREVIEW_BYTES = 2 * 1024 * 1024

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("CardFrame")
        self._current_media_path: str = ""
        self._current_file_path: str = ""
        self._backup_manager: Optional[BackupManager] = None
        self._base_folder: str = ""
        self._loading_preview = False
        self._preview_start_sec: float = 0.0
        self._ffplay_proc: Optional[subprocess.Popen] = None
        self._is_playing = False
        self._elapsed_ms = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        header = QHBoxLayout()
        icon_lbl = QLabel()
        icon_lbl.setPixmap(get_ui_icon("live_preview", "#3DAEE9", 18).pixmap(18, 18))
        header.addWidget(icon_lbl)

        self.title_lbl = QLabel(tr("preview_title"))
        self.title_lbl.setStyleSheet("font-weight: 600; font-size: 13px; color: #EFF0F1;")
        header.addWidget(self.title_lbl)
        header.addStretch()

        self.btn_test_play = QPushButton(tr("btn_test_play"))
        self.btn_test_play.setIcon(get_ui_icon("test_sync_play", "#1ABC9C", 16))
        self.btn_test_play.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_test_play.setEnabled(False)
        self.btn_test_play.setToolTip(tr("btn_test_play_tip"))
        self.btn_test_play.setStyleSheet(
            """
            QPushButton {
                background-color: #173330;
                color: #1ABC9C;
                border: 1px solid #1ABC9C;
                border-radius: 6px;
                padding: 4px 10px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #1E4641; }
            QPushButton:disabled {
                background-color: #1B2026;
                color: #5C6773;
                border: 1px solid #2E3640;
            }
            """
        )
        self.btn_test_play.clicked.connect(self.toggle_preview_audio)
        header.addWidget(self.btn_test_play)

        self.btn_open_player = QPushButton(tr("btn_open_player"))
        self.btn_open_player.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_player.setEnabled(False)
        self.btn_open_player.setToolTip(tr("btn_open_player_tip"))
        self.btn_open_player.setStyleSheet(
            "QPushButton { padding: 4px 9px; font-size: 11px; }"
        )
        self.btn_open_player.clicked.connect(
            lambda: self.open_player_requested.emit(self._current_media_path, self._current_file_path)
        )
        header.addWidget(self.btn_open_player)

        self.btn_save_edit = QPushButton(tr("btn_save_edit"))
        self.btn_save_edit.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save_edit.setEnabled(False)
        self.btn_save_edit.setToolTip(tr("btn_save_edit_tip"))
        self.btn_save_edit.setStyleSheet(
            "QPushButton { background-color: #163244; color: #3DAEE9; border: 1px solid #3DAEE9; border-radius: 6px; padding: 4px 9px; font-size: 11px; font-weight: 600; }"
            "QPushButton:disabled { background-color: #1B2026; color: #5C6773; border-color: #2E3640; }"
        )
        self.btn_save_edit.clicked.connect(self.save_manual_edit)
        header.addWidget(self.btn_save_edit)
        layout.addLayout(header)

        self.play_progress = QProgressBar()
        self.play_progress.setRange(0, 5000)
        self.play_progress.setValue(0)
        self.play_progress.setTextVisible(False)
        self.play_progress.setFixedHeight(4)
        self.play_progress.setStyleSheet(
            """
            QProgressBar { background-color: #12161B; border: none; border-radius: 2px; }
            QProgressBar::chunk { background-color: #1ABC9C; border-radius: 2px; }
            """
        )
        layout.addWidget(self.play_progress)

        self.tabs = QTabWidget()
        self.editor = QPlainTextEdit()
        self.editor.setReadOnly(False)
        self.editor.textChanged.connect(self._on_editor_changed)
        self.editor.setFont(_make_monospace_font(10))
        self.editor.setPlainText(tr("preview_empty"))
        self.highlighter = LyricSyntaxHighlighter(self.editor.document())
        self.tabs.addTab(self.editor, tr("tab_preview"))

        self.diff_editor = QPlainTextEdit()
        self.diff_editor.setReadOnly(True)
        self.diff_editor.setFont(_make_monospace_font(9))
        self.diff_editor.setPlainText(tr("diff_no_backup"))
        self.diff_highlighter = DiffSyntaxHighlighter(self.diff_editor.document())
        self.tabs.addTab(self.diff_editor, tr("tab_diff"))
        layout.addWidget(self.tabs, 1)

        self._player = None
        self._audio_out = None
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._on_tick)

    def show_diff_tab(self) -> None:
        self.tabs.setCurrentIndex(1)

    def retranslate_ui(self) -> None:
        self.tabs.setTabText(0, tr("tab_preview"))
        self.tabs.setTabText(1, tr("tab_diff"))
        self.btn_test_play.setText(tr("btn_test_stop") if self._is_playing else tr("btn_test_play"))
        self.btn_test_play.setToolTip(tr("btn_test_play_tip"))
        self.btn_open_player.setText(tr("btn_open_player"))
        self.btn_open_player.setToolTip(tr("btn_open_player_tip"))
        self.btn_save_edit.setText(tr("btn_save_edit"))
        self.btn_save_edit.setToolTip(tr("btn_save_edit_tip"))
        if not self._current_file_path:
            self.title_lbl.setText(tr("preview_title"))
            self.editor.setPlainText(tr("preview_empty"))
            self.diff_editor.setPlainText(tr("diff_no_backup"))

    def load_file_preview(
        self,
        file_path: str,
        media_path: str = "",
        backup_manager: Optional[BackupManager] = None,
        base_folder: str = "",
    ) -> None:
        """Memuat isi file hasil dan diff terhadap file backup asli."""
        self.stop_preview_audio()
        self._loading_preview = True
        self._current_file_path = file_path
        self._current_media_path = media_path if media_path and os.path.exists(media_path) else ""
        self._backup_manager = backup_manager
        self._base_folder = base_folder
        self.btn_test_play.setEnabled(bool(self._current_media_path))
        self.btn_open_player.setEnabled(bool(self._current_media_path or (file_path and os.path.exists(file_path))))
        self.btn_save_edit.setEnabled(False)

        if not file_path or not os.path.exists(file_path):
            self.title_lbl.setText(tr("preview_title"))
            self.editor.setPlainText(tr("preview_missing"))
            self.diff_editor.setPlainText(tr("diff_no_backup"))
            self._preview_start_sec = 0.0
            self._loading_preview = False
            return

        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self.PREVIEW_TEXT_EXTENSIONS:
            self.title_lbl.setText(os.path.basename(file_path))
            self.editor.setPlainText(tr("preview_missing"))
            self.diff_editor.setPlainText(tr("diff_no_backup"))
            self._preview_start_sec = 0.0
            self._loading_preview = False
            return

        self.title_lbl.setText(os.path.basename(file_path))
        try:
            file_size = os.path.getsize(file_path)
            with open(file_path, "rb") as f:
                raw_bytes = f.read(self.MAX_PREVIEW_BYTES)
            content = decode_text_bytes(raw_bytes).replace("\x00", "")
            if file_size > self.MAX_PREVIEW_BYTES:
                content += "\n\n... [Truncated at 2 MB] ..."
            self.editor.setPlainText(content)
            self._preview_start_sec = self._detect_first_vocal_timestamp(content)
            self._load_diff_view(file_path, content, backup_manager, base_folder)
        except OSError as e:
            self.editor.setPlainText(f"Error: {e}")
            self.diff_editor.setPlainText(tr("diff_no_backup"))
            self._preview_start_sec = 0.0
        finally:
            self._loading_preview = False


    def _on_editor_changed(self) -> None:
        if self._loading_preview:
            return
        can_save = bool(
            self._current_file_path
            and os.path.isfile(self._current_file_path)
            and os.path.splitext(self._current_file_path)[1].lower() in self.PREVIEW_TEXT_EXTENSIONS
        )
        self.btn_save_edit.setEnabled(can_save)

    def save_manual_edit(self) -> None:
        if not self._current_file_path or not os.path.isfile(self._current_file_path):
            return
        content = self.editor.toPlainText()
        if self._backup_manager and self._base_folder:
            self._backup_manager.ensure_backup(self._current_file_path, self._base_folder)
        tmp_path = self._current_file_path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8", newline="") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self._current_file_path)
            self.btn_save_edit.setEnabled(False)
            self._load_diff_view(
                self._current_file_path, content, self._backup_manager, self._base_folder
            )
            self.preview_log.emit(
                tr("edit_saved_log", name=os.path.basename(self._current_file_path))
            )
        except OSError as exc:
            self.preview_log.emit(f"[ERROR] {exc}")
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def _load_diff_view(
        self,
        file_path: str,
        current_content: str,
        backup_manager: Optional[BackupManager],
        base_folder: str,
    ) -> None:
        if not backup_manager or not base_folder:
            self.diff_editor.setPlainText(tr("diff_no_backup"))
            return
        try:
            backup_path = backup_manager.get_backup_path(file_path, base_folder)
        except Exception:
            backup_path = ""
        if not backup_path or not os.path.exists(backup_path):
            self.diff_editor.setPlainText(tr("diff_no_backup"))
            return
        try:
            with open(backup_path, "rb") as f:
                old_text = decode_text_bytes(f.read(self.MAX_PREVIEW_BYTES)).replace("\x00", "")
        except OSError:
            self.diff_editor.setPlainText(tr("diff_no_backup"))
            return

        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(),
                current_content.splitlines(),
                fromfile="backup",
                tofile="current",
                lineterm="",
                n=2,
            )
        )
        if not diff_lines:
            self.diff_editor.setPlainText(tr("diff_identical"))
        else:
            self.diff_editor.setPlainText(tr("diff_header") + "\n".join(diff_lines[:500]))

    def _detect_first_vocal_timestamp(self, content: str) -> float:
        for line in content.splitlines():
            m = re.match(r"^\[(\d{2}):(\d{2})\.(\d{2,3})\]\s*(.+)$", line.strip())
            if m and m.group(4).strip():
                return int(m.group(1)) * 60.0 + int(m.group(2)) + int(m.group(3)) / 100.0
            m_srt = re.match(r"^(\d{2}):(\d{2}):(\d{2})[,\.](\d{3})\s*-->", line.strip())
            if m_srt:
                return (
                    int(m_srt.group(1)) * 3600.0
                    + int(m_srt.group(2)) * 60.0
                    + int(m_srt.group(3))
                )
        return 0.0

    def toggle_preview_audio(self) -> None:
        if self._is_playing:
            self.stop_preview_audio()
        else:
            self.start_preview_audio()

    def start_preview_audio(self) -> None:
        if not self._current_media_path:
            return
        self.stop_preview_audio()
        start_sec = self._preview_start_sec
        self._is_playing = True
        self._elapsed_ms = 0
        self.play_progress.setValue(0)
        self.btn_test_play.setText(tr("btn_test_stop"))

        used_player = False
        ffplay_path = shutil.which("ffplay")
        if ffplay_path:
            try:
                self._ffplay_proc = subprocess.Popen(
                    [
                        ffplay_path,
                        "-nodisp",
                        "-autoexit",
                        "-loglevel",
                        "quiet",
                        "-ss",
                        f"{start_sec:.2f}",
                        "-t",
                        "5",
                        self._current_media_path,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=clean_external_process_env(),
                )
                used_player = True
            except Exception:
                self._ffplay_proc = None

        if not used_player:
            try:
                global QAudioOutput, QMediaPlayer
                if QMediaPlayer is None:
                    from PySide6.QtMultimedia import QAudioOutput as QtAudioOutput
                    from PySide6.QtMultimedia import QMediaPlayer as QtMediaPlayer
                    QAudioOutput = QtAudioOutput
                    QMediaPlayer = QtMediaPlayer
                if self._player is None:
                    self._player = QMediaPlayer(self)
                    self._audio_out = QAudioOutput(self)
                    self._audio_out.setVolume(0.85)
                    self._player.setAudioOutput(self._audio_out)
                self._player.setSource(QUrl.fromLocalFile(self._current_media_path))
                self._player.setPosition(int(start_sec * 1000))
                self._player.play()
                used_player = True
            except Exception:
                used_player = False

        if not used_player:
            self.preview_log.emit(
                "[PERINGATAN] Qt Multimedia / ffplay tidak tersedia untuk pratinjau audio."
            )

        self.preview_log.emit(
            f"[PREVIEW] 5s @ {start_sec:.2f}s -> {os.path.basename(self._current_media_path)}"
        )
        self._timer.start()

    def stop_preview_audio(self) -> None:
        self._timer.stop()
        self._is_playing = False
        self._elapsed_ms = 0
        self.play_progress.setValue(0)
        self.btn_test_play.setText(tr("btn_test_play"))
        if self._player is not None:
            try:
                self._player.stop()
            except Exception:
                pass
        if self._ffplay_proc is not None:
            try:
                self._ffplay_proc.terminate()
                try:
                    self._ffplay_proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self._ffplay_proc.kill()
                    self._ffplay_proc.wait(timeout=1.0)
            except (OSError, subprocess.SubprocessError):
                pass
            finally:
                self._ffplay_proc = None

    def _on_tick(self) -> None:
        self._elapsed_ms += 100
        self.play_progress.setValue(min(5000, self._elapsed_ms))
        if self._ffplay_proc is not None and self._ffplay_proc.poll() is not None:
            self.stop_preview_audio()
            return
        if self._elapsed_ms >= 5000:
            self.stop_preview_audio()


class ConsoleLogWidget(QFrame):
    """Panel log konsol terminal real-time untuk memantau proses QThread."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("CardFrame")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(6)

        header = QHBoxLayout()
        self.title_lbl = QLabel(tr("console_title"))
        self.title_lbl.setStyleSheet("font-weight: 600; font-size: 12px; color: #9AA5B1;")
        header.addWidget(self.title_lbl)
        header.addStretch()

        self.btn_clear = QPushButton(tr("btn_clear_log"))
        self.btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clear.setToolTip(tr("btn_clear_log_tip"))
        self.btn_clear.setStyleSheet(
            """
            QPushButton {
                background-color: transparent;
                color: #7F8C8D;
                border: 1px solid #2E3640;
                border-radius: 5px;
                padding: 2px 8px;
                font-size: 11px;
            }
            QPushButton:hover { color: #EFF0F1; border-color: #3DAEE9; }
            """
        )
        self.btn_clear.clicked.connect(self.clear_logs)
        header.addWidget(self.btn_clear)
        layout.addLayout(header)

        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setFont(_make_monospace_font(9))
        self.console.setStyleSheet(
            """
            QPlainTextEdit {
                background-color: #0E1116;
                color: #CFD8DC;
                border: 1px solid #252C34;
                border-radius: 6px;
                padding: 6px;
            }
            """
        )
        layout.addWidget(self.console)

    def retranslate_ui(self) -> None:
        self.title_lbl.setText(tr("console_title"))
        self.btn_clear.setText(tr("btn_clear_log"))
        self.btn_clear.setToolTip(tr("btn_clear_log_tip"))

    def append_log(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        color = "#CFD8DC"
        if "OK (" in message or "[SELESAI" in message or "[WHISPER OK]" in message:
            color = "#1ABC9C"
        elif any(
            tag in message
            for tag in ("[REPAIR", "[CIRCUIT BREAKER]", "[PERINGATAN]", "[VRAM]", "[HALLUCINATION]")
        ):
            color = "#F6B93B"
        elif "[GAGAL" in message or "[ERROR" in message:
            color = "#E74C3C"
        elif any(
            tag in message
            for tag in ("[GPU ALIGN]", "[MODEL]", "[WHISPER]", "[EMBEDDED]", "[INDEX]", "[SOFTSUB]")
        ):
            color = "#3DAEE9"

        escaped = (
            message.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        html = f'<span style="color:#5C6773;">[{ts}]</span> <span style="color:{color};">{escaped}</span>'
        self.console.appendHtml(html)
        self.console.moveCursor(QTextCursor.MoveOperation.End)

    def clear_logs(self) -> None:
        self.console.clear()
