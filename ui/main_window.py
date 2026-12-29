"""
Jendela Utama SyncLingo (1440x900) dengan estetika KDE Plasma Breeze Dark:
- Header atas ringkas dengan tombol Panduan Mode (?) & pemilih bahasa UI (ID | EN) live switch.
- Sidebar kiri (240px): Mode Lirik (.LRC) & Subtitle Film (.SRT/.ASS), Utilitas, Status GPU CUDA.
- Workspace ramping tanpa banner permanen:
  1. Toolbar aksi + contextual hint dinamis 1 baris di bawah baris toggle.
  2. FilterChipBar (Semua, Siap Generate, Perlu Cek / Halusinasi, Sudah Rapi) berbasis in-memory index.
  3. Tabel antrean 7 kolom (termasuk ModelBadgeButton yang bisa diklik untuk override manual).
  4. Panel kanan: LivePreviewPanel (tab Pratinjau + tab Diff) & Log Konsol real-time.
"""

import os
import shlex
import shutil
import subprocess
from typing import Dict, List, Optional, Set

from PySide6.QtCore import QItemSelectionModel, QEvent, QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QInputDialog,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from ..core.backup_manager import BackupManager
from ..core.gpu_aligner import GPUForcedAligner, get_gpu_hardware_info_fast
from ..core.library_index import (
    LibraryIndex,
    build_media_cache_key,
    enrich_item_metadata,
    save_file_override,
)
from ..core.lrc_engine import AUDIO_EXTENSIONS, LRCEngine
from ..core.srt_engine import (
    SUBTITLE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    SRTEngine,
    probe_audio_tracks,
)
from ..core.translator import ALL_PROVIDER_ORDER, MultiProviderTranslator
from ..workers.batch_worker import BatchProcessWorker, ScanDirectoryWorker
from .dialogs import (
    BackupManagerDialog,
    BatchSummaryDialog,
    CacheViewerDialog,
    ModeGuideDialog,
    QuickDoctorDialog,
    SettingsDialog,
)
from .formatters import DiffDiskCache, format_duration_human, format_start_process_label
from .i18n import get_language, i18n, load_ui_config, save_ui_config, set_language, tr
from .icons import get_app_icon, get_ui_icon
from .widgets import (
    ConsoleLogWidget,
    FilterChipBar,
    LivePreviewPanel,
    ModelBadgeButton,
    StatusBadge,
    ToggleSwitch,
)


class SyncLingoMainWindow(QMainWindow):
    """Jendela utama aplikasi desktop SyncLingo."""

    def __init__(self):
        super().__init__()
        self.setWindowIcon(get_app_icon(64))
        self.resize(1440, 900)
        self.setMinimumWidth(640)

        cfg = load_ui_config()
        self._current_mode = str(cfg.get("last_mode", "lyrics"))
        if self._current_mode not in ("lyrics", "movie"):
            self._current_mode = "lyrics"
        self._folder_lyrics = str(cfg.get("folder_lyrics", os.path.expanduser("~/Musik")))
        self._folder_movie = str(cfg.get("folder_movie", os.path.expanduser("~/Video")))
        self._audio_player_cmd = str(cfg.get("audio_player_cmd", "default") or "default")
        self._video_player_cmd = str(cfg.get("video_player_cmd", "default") or "default")
        self._desktop_notifications = bool(cfg.get("desktop_notifications", True))
        self._filter_lyrics = ""
        self._filter_movie = ""
        self._lyrics_options: Dict[str, object] = {}
        self._items_lyrics: List[Dict[str, str]] = []
        self._items_movie: List[Dict[str, str]] = []
        self._movie_options: Dict[str, object] = {}
        self._closing = False
        self._close_after_worker = False
        self._device = "auto"
        self._subtitle_folder = str(cfg.get("subtitle_folder", "") or "")
        self._generate_targets: List[Dict[str, str]] = []
        self._visible_items: List[Dict[str, str]] = []
        self._checked_paths_override: Optional[Set[str]] = None
        self._cuda_ok = False
        self._gpu_name = ""
        self._hint_key = "hint_default_lyrics"

        self._scan_worker: Optional[ScanDirectoryWorker] = None
        self._batch_worker: Optional[BatchProcessWorker] = None
        self._retired_workers: List[ScanDirectoryWorker] = []

        self.library_index = LibraryIndex()
        self.diff_cache = DiffDiskCache(max_entries=20)
        self.backup_manager = BackupManager(".lrc_backup")
        self.movie_backup_manager = BackupManager(".srt_backup")
        self.active_backup_manager = self.backup_manager
        self.translator = MultiProviderTranslator()
        self.lrc_engine = LRCEngine(self.translator, self.backup_manager)
        self.srt_engine = SRTEngine(self.translator, self.movie_backup_manager)
        self.gpu_aligner = GPUForcedAligner(self.translator, self.backup_manager)

        self._build_ui()
        self._connect_signals()
        self._sync_initial_mode_widgets()
        i18n.add_listener(self._on_language_changed)
        self.retranslate_ui()
        self.log_console.append_log(tr("log_startup"))

        QTimer.singleShot(40, self.scan_current_directory)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.sidebar = self._build_sidebar()
        root_layout.addWidget(self.sidebar)
        root_layout.addWidget(self._build_workspace(), 1)

    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame()
        sidebar.setObjectName("SidebarFrame")
        sidebar.setFixedWidth(236)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 16, 14, 14)
        layout.setSpacing(8)

        brand_row = QHBoxLayout()
        logo_lbl = QLabel()
        logo_lbl.setPixmap(get_app_icon(38).pixmap(38, 38))
        brand_row.addWidget(logo_lbl)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        app_title = QLabel("SyncLingo")
        app_title.setStyleSheet("font-size: 17px; font-weight: 700; color: #EFF0F1;")
        self.lbl_app_sub = QLabel()
        self.lbl_app_sub.setStyleSheet("font-size: 11px; color: #8C9BA5;")
        title_col.addWidget(app_title)
        title_col.addWidget(self.lbl_app_sub)
        brand_row.addLayout(title_col)
        brand_row.addStretch()
        layout.addLayout(brand_row)

        sep1 = QFrame()
        sep1.setFrameShape(QFrame.Shape.HLine)
        sep1.setStyleSheet("color: #2E3640;")
        layout.addWidget(sep1)

        self.lbl_mode_hdr = QLabel()
        self.lbl_mode_hdr.setStyleSheet(
            "font-size: 10px; font-weight: 700; color: #6C7A89; letter-spacing: 0.8px;"
        )
        layout.addWidget(self.lbl_mode_hdr)

        self.btn_tab_lyrics = QPushButton()
        self.btn_tab_lyrics.setIcon(get_ui_icon("lyrics_mode", "#3DAEE9", 20))
        self.btn_tab_lyrics.setIconSize(QSize(20, 20))
        self.btn_tab_lyrics.setCheckable(True)
        self.btn_tab_lyrics.setChecked(True)
        self.btn_tab_lyrics.setObjectName("ModeTabButton")
        self.btn_tab_lyrics.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.btn_tab_lyrics)

        self.btn_tab_movie = QPushButton()
        self.btn_tab_movie.setIcon(get_ui_icon("movie_mode", "#9AA5B1", 20))
        self.btn_tab_movie.setIconSize(QSize(20, 20))
        self.btn_tab_movie.setCheckable(True)
        self.btn_tab_movie.setChecked(False)
        self.btn_tab_movie.setObjectName("ModeTabButton")
        self.btn_tab_movie.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.btn_tab_movie)

        layout.addSpacing(8)
        self.lbl_util_hdr = QLabel()
        self.lbl_util_hdr.setStyleSheet(
            "font-size: 10px; font-weight: 700; color: #6C7A89; letter-spacing: 0.8px;"
        )
        layout.addWidget(self.lbl_util_hdr)

        self.btn_menu_backup = QPushButton()
        self.btn_menu_backup.setIcon(get_ui_icon("backup_shield", "#BDC3C7", 18))
        self.btn_menu_backup.setObjectName("UtilityButton")
        self.btn_menu_backup.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.btn_menu_backup)

        self.btn_menu_cache = QPushButton()
        self.btn_menu_cache.setIcon(get_ui_icon("cache_db", "#BDC3C7", 18))
        self.btn_menu_cache.setObjectName("UtilityButton")
        self.btn_menu_cache.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.btn_menu_cache)

        self.btn_menu_settings = QPushButton()
        self.btn_menu_settings.setIcon(get_ui_icon("settings_gear", "#BDC3C7", 18))
        self.btn_menu_settings.setObjectName("UtilityButton")
        self.btn_menu_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.btn_menu_settings)

        self.btn_doctor = QPushButton()
        self.btn_doctor.setIcon(get_ui_icon("repair_drift", "#1ABC9C", 18))
        self.btn_doctor.setObjectName("UtilityButton")
        self.btn_doctor.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.btn_doctor)

        layout.addStretch()

        gpu_card = QFrame()
        gpu_card.setObjectName("CardFrame")
        gpu_layout = QVBoxLayout(gpu_card)
        gpu_layout.setContentsMargins(10, 10, 10, 10)
        gpu_layout.setSpacing(6)

        self._cuda_ok, self._gpu_name = get_gpu_hardware_info_fast()
        status_row = QHBoxLayout()
        dot = QLabel("●")
        dot.setStyleSheet(
            f"color: {'#1ABC9C' if self._cuda_ok else '#F6B93B'}; font-size: 12px;"
        )
        status_row.addWidget(dot)

        self.lbl_cuda = QLabel()
        self.lbl_cuda.setStyleSheet(
            f"color: {'#1ABC9C' if self._cuda_ok else '#F6B93B'}; font-weight: 700; font-size: 12px;"
        )
        status_row.addWidget(self.lbl_cuda)
        status_row.addStretch()
        gpu_layout.addLayout(status_row)

        self.lbl_gpu_name = QLabel(self._gpu_name)
        self.lbl_gpu_name.setWordWrap(True)
        self.lbl_gpu_name.setStyleSheet("color: #9AA5B1; font-size: 11px;")
        gpu_layout.addWidget(self.lbl_gpu_name)

        model_row = QHBoxLayout()
        self.lbl_whisper = QLabel()
        self.lbl_whisper.setStyleSheet("color: #BDC3C7; font-size: 11px;")
        model_row.addWidget(self.lbl_whisper)

        self.combo_whisper_model = QComboBox()
        self.combo_whisper_model.addItem("small", "small")
        self.combo_whisper_model.addItem("large-v3-turbo", "large-v3-turbo")
        self.combo_whisper_model.setCurrentIndex(0)
        model_row.addWidget(self.combo_whisper_model, 1)
        gpu_layout.addLayout(model_row)

        layout.addWidget(gpu_card)
        return sidebar

    def _build_workspace(self) -> QWidget:
        workspace = QWidget()
        layout = QVBoxLayout(workspace)
        layout.setContentsMargins(14, 10, 14, 12)
        layout.setSpacing(8)

        # Header tipis di atas workspace: Judul mode + tombol (?) + pemilih bahasa ID | EN
        header_row = QHBoxLayout()
        header_row.setSpacing(8)

        self.lbl_active_mode = QLabel()
        self.lbl_active_mode.setStyleSheet("font-size: 15px; font-weight: 700; color: #EFF0F1;")
        header_row.addWidget(self.lbl_active_mode)

        self.btn_mode_guide = QPushButton("?")
        self.btn_mode_guide.setObjectName("GuideIconButton")
        self.btn_mode_guide.setFixedSize(24, 24)
        self.btn_mode_guide.setCursor(Qt.CursorShape.PointingHandCursor)
        header_row.addWidget(self.btn_mode_guide)

        header_row.addStretch()

        lang_group = QFrame()
        lang_group.setObjectName("LangSwitcherFrame")
        lg_ly = QHBoxLayout(lang_group)
        lg_ly.setContentsMargins(2, 2, 2, 2)
        lg_ly.setSpacing(2)

        self.btn_lang_id = QPushButton("ID")
        self.btn_lang_id.setObjectName("LangToggleButton")
        self.btn_lang_id.setCheckable(True)
        self.btn_lang_id.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_lang_id.setChecked(get_language() == "id")

        self.btn_lang_en = QPushButton("EN")
        self.btn_lang_en.setObjectName("LangToggleButton")
        self.btn_lang_en.setCheckable(True)
        self.btn_lang_en.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_lang_en.setChecked(get_language() == "en")

        lg_ly.addWidget(self.btn_lang_id)
        lg_ly.addWidget(self.btn_lang_en)
        header_row.addWidget(lang_group)
        layout.addLayout(header_row)

        # Toolbar utama
        top_bar = QFrame()
        top_bar.setObjectName("CardFrame")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(10, 8, 10, 8)
        top_layout.setSpacing(6)

        self.input_folder = QLineEdit(self._folder_lyrics if self._current_mode == 'lyrics' else self._folder_movie)
        self.input_folder.setMinimumWidth(120)
        top_layout.addWidget(self.input_folder, 2)

        self.btn_browse = QPushButton()
        self.btn_browse.setIcon(get_ui_icon("folder_scan", "#EFF0F1", 16))
        self.btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        top_layout.addWidget(self.btn_browse)

        self.btn_subtitle_folder = QPushButton()
        self.btn_subtitle_folder.setIcon(get_ui_icon("folder_scan", "#3DAEE9", 16))
        self.btn_subtitle_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_subtitle_folder.setVisible(False)
        top_layout.addWidget(self.btn_subtitle_folder)

        self.btn_clear_sub_folder = QPushButton("×")
        self.btn_clear_sub_folder.setFixedWidth(26)
        self.btn_clear_sub_folder.setVisible(False)
        self.btn_clear_sub_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        top_layout.addWidget(self.btn_clear_sub_folder)

        self.input_filter = QLineEdit()
        self.input_filter.setMinimumWidth(120)
        top_layout.addWidget(self.input_filter, 1)

        self.btn_start_batch = QPushButton()
        self.btn_start_batch.setIcon(get_ui_icon("gpu_cuda", "#12161B", 16))
        self.btn_start_batch.setObjectName("PrimaryButton")
        self.btn_start_batch.setCursor(Qt.CursorShape.PointingHandCursor)
        top_layout.addWidget(self.btn_start_batch)

        self.btn_regenerate_batch = QPushButton()
        self.btn_regenerate_batch.setIcon(get_ui_icon("word_sync", "#F6B93B", 16))
        self.btn_regenerate_batch.setCursor(Qt.CursorShape.PointingHandCursor)
        top_layout.addWidget(self.btn_regenerate_batch)
        self.btn_regenerate_batch.setVisible(False)

        self.btn_extract_softsub = QPushButton()
        self.btn_extract_softsub.setIcon(get_ui_icon("movie_mode", "#1ABC9C", 16))
        self.btn_extract_softsub.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_extract_softsub.setVisible(False)
        top_layout.addWidget(self.btn_extract_softsub)
        self.btn_extract_softsub.setVisible(False)

        self.btn_repair_drift = QPushButton()
        self.btn_repair_drift.setIcon(get_ui_icon("repair_drift", "#12161B", 16))
        self.btn_repair_drift.setObjectName("WarningButton")
        self.btn_repair_drift.setCursor(Qt.CursorShape.PointingHandCursor)
        top_layout.addWidget(self.btn_repair_drift)
        self.btn_repair_drift.setVisible(False)

        self.btn_safe_stop = QPushButton()
        self.btn_safe_stop.setObjectName("DangerButton")
        self.btn_safe_stop.setEnabled(False)
        self.btn_safe_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        top_layout.addWidget(self.btn_safe_stop)

        layout.addWidget(top_bar)

        # Baris toggle konfigurasi + contextual hint 1 baris
        config_bar = QFrame()
        config_bar.setObjectName("CardFrame")
        config_outer = QVBoxLayout(config_bar)
        config_outer.setContentsMargins(10, 7, 10, 6)
        config_outer.setSpacing(6)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(10)

        config_layout = QHBoxLayout()
        config_layout.setSpacing(10)

        self.mode_segment = QFrame()
        self.mode_segment.setObjectName("ModeSegment")
        self.mode_segment.setStyleSheet(
            """
            QFrame#ModeSegment {
                background-color: #161B21;
                border: 1px solid #303944;
                border-radius: 8px;
                padding: 3px;
            }
            """
        )
        mode_segment_layout = QHBoxLayout(self.mode_segment)
        mode_segment_layout.setContentsMargins(5, 2, 5, 2)
        mode_segment_layout.setSpacing(8)

        self.toggle_bilingual = ToggleSwitch("", True, "#1ABC9C")
        self.toggle_bilingual.installEventFilter(self)
        self.lbl_preset = QLabel()
        self.lbl_preset.setStyleSheet("color: #8C9BA5; font-size: 11px;")
        preset_row.addWidget(self.lbl_preset)

        self.combo_preset = QComboBox()
        for pk in ("auto", "music_normal", "phonk_slowed", "movie_en", "anime_jp", "movie_auto", "custom"):
            self.combo_preset.addItem("", pk)
        self.combo_preset.setMinimumWidth(220)
        self.combo_preset.setMaximumWidth(280)
        preset_row.addWidget(self.combo_preset)
        self.lbl_preset.setVisible(True)
        self.combo_preset.setVisible(True)
        self.lbl_preset_hint = QLabel()
        self.lbl_preset_hint.setObjectName("PresetHintLabel")
        self.lbl_preset_hint.setStyleSheet("color: #F6B93B; font-size: 10px;")
        self.lbl_preset_hint.setWordWrap(False)
        self.lbl_preset_hint.setMinimumWidth(0)
        preset_row.addWidget(self.lbl_preset_hint, 1)

        mode_segment_layout.addWidget(self.toggle_bilingual)
        self.toggle_target_only = ToggleSwitch("")
        self.toggle_target_only.installEventFilter(self)
        mode_segment_layout.addWidget(self.toggle_target_only)
        config_layout.addWidget(self.mode_segment)

        self.combo_src_lang = QComboBox()
        for code in ("auto", "en", "ja", "ko", "zh", "id"):
            self.combo_src_lang.addItem("", code)
        config_layout.addWidget(self.combo_src_lang)
        self.combo_src_lang.setVisible(False)

        lbl_arrow = QLabel("→")
        lbl_arrow.setStyleSheet("color: #7F8C8D; font-weight: bold;")
        config_layout.addWidget(lbl_arrow)

        self.combo_tgt_lang = QComboBox()
        for code in ("id", "en", "ja"):
            self.combo_tgt_lang.addItem("", code)
        self.combo_tgt_lang.setStyleSheet(
            """
            QComboBox {
                background-color: #161B21;
                border: 1px solid #3DAEE9;
                border-radius: 7px;
                padding: 5px 8px;
                color: #EFF0F1;
                font-weight: 700;
            }
            QComboBox:hover { border-color: #52B8ED; }
            """
        )
        config_layout.addWidget(self.combo_tgt_lang)

        self.combo_api_priority = QComboBox()
        self.combo_api_priority.addItem("", "auto")
        for p in ALL_PROVIDER_ORDER:
            self.combo_api_priority.addItem(f"API: {p}", p)
        config_layout.addWidget(self.combo_api_priority)
        self.combo_api_priority.setVisible(False)

        vsep1 = QFrame()
        vsep1.setFrameShape(QFrame.Shape.VLine)
        vsep1.setStyleSheet("color: #2E3640;")
        config_layout.addWidget(vsep1)
        vsep1.setVisible(False)

        self.dynamic_config_stack = QStackedWidget()

        page_lyrics_cfg = QWidget()
        ly_lrc_cfg = QHBoxLayout(page_lyrics_cfg)
        ly_lrc_cfg.setContentsMargins(0, 0, 0, 0)
        ly_lrc_cfg.setSpacing(10)

        self.toggle_gpu_word_sync = ToggleSwitch("", True, "#3DAEE9")
        self.toggle_gpu_word_sync.installEventFilter(self)
        ly_lrc_cfg.addWidget(self.toggle_gpu_word_sync)

        self.lbl_avg_tempo = QLabel("—")
        self.lbl_avg_tempo.setStyleSheet(
            "background-color: #163244; color: #3DAEE9; padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 600;"
        )
        ly_lrc_cfg.addWidget(self.lbl_avg_tempo)

        self.toggle_force_realign = ToggleSwitch("", False, "#F6B93B")
        self.toggle_force_realign.installEventFilter(self)
        ly_lrc_cfg.addWidget(self.toggle_force_realign)
        self.toggle_online_lyrics = ToggleSwitch("", False, "#4ECDC4")
        self.toggle_online_lyrics.setVisible(False)
        self.toggle_online_subtitles = ToggleSwitch("", False, "#4ECDC4")
        self.toggle_online_subtitles.setVisible(False)
        self._opensubtitles_api_key = ""
        self.dynamic_config_stack.addWidget(page_lyrics_cfg)

        page_movie_cfg = QWidget()
        ly_mov_cfg = QHBoxLayout(page_movie_cfg)
        ly_mov_cfg.setContentsMargins(0, 0, 0, 0)
        ly_mov_cfg.setSpacing(10)

        self.toggle_extract_sub = ToggleSwitch("", True, "#3DAEE9")
        self.toggle_extract_sub.installEventFilter(self)
        ly_mov_cfg.addWidget(self.toggle_extract_sub)

        self.lbl_audio_track = QLabel()
        self.lbl_audio_track.setStyleSheet("color: #BDC3C7; font-size: 11px;")
        ly_mov_cfg.addWidget(self.lbl_audio_track)

        self.combo_audio_track = QComboBox()
        self.combo_audio_track.addItem("Auto (0)", 0)
        self.combo_audio_track.setMaximumWidth(150)
        ly_mov_cfg.addWidget(self.combo_audio_track)

        self.lbl_max_chars = QLabel()
        self.lbl_max_chars.setStyleSheet("color: #BDC3C7; font-size: 11px;")
        ly_mov_cfg.addWidget(self.lbl_max_chars)

        self.spin_max_chars = QSpinBox()
        self.spin_max_chars.setRange(24, 80)
        self.spin_max_chars.setValue(42)
        ly_mov_cfg.addWidget(self.spin_max_chars)
        self.dynamic_config_stack.addWidget(page_movie_cfg)

        config_layout.addWidget(self.dynamic_config_stack)
        self.dynamic_config_stack.setVisible(False)

        vsep2 = QFrame()
        vsep2.setFrameShape(QFrame.Shape.VLine)
        vsep2.setStyleSheet("color: #2E3640;")
        config_layout.addWidget(vsep2)
        vsep2.setVisible(False)

        self.toggle_auto_backup = ToggleSwitch("", True, "#1ABC9C")
        self.toggle_auto_backup.installEventFilter(self)
        config_layout.addWidget(self.toggle_auto_backup)

        self.toggle_auto_generate = ToggleSwitch("", False, "#F6B93B")
        self.toggle_auto_generate.installEventFilter(self)
        config_layout.addWidget(self.toggle_auto_generate)
        self.toggle_auto_backup.setVisible(False)
        self.toggle_auto_generate.setVisible(False)

        self.btn_options = QPushButton()
        self.btn_options.setObjectName("UtilityButton")
        self.btn_options.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_options.setStyleSheet(
            """
            QPushButton {
                background-color: #1A2027;
                color: #EFF0F1;
                border: 1px solid #3DAEE9;
                border-radius: 7px;
                padding: 6px 10px;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton:hover {
                background-color: #163244;
                border-color: #52B8ED;
            }
            """
        )
        preset_row.addWidget(self.btn_options)
        self.options_menu = QMenu(self)
        self.options_menu.setMinimumWidth(280)
        self.options_menu.setStyleSheet(
            """
            QMenu {
                background-color: #1A2027;
                color: #EFF0F1;
                border: 1px solid #3A4652;
                border-radius: 9px;
                padding: 6px;
            }
            QMenu::item {
                min-height: 26px;
                padding: 6px 12px 6px 10px;
                margin: 2px 4px;
                border: 1px solid transparent;
                border-radius: 6px;
            }
            QMenu::item:selected {
                background-color: #163244;
                color: #3DAEE9;
                border: 1px solid #2E668A;
            }
            QMenu::item:checked {
                background-color: #163244;
                color: #3DAEE9;
                border: 1px solid #3DAEE9;
                font-weight: 700;
            }
            QMenu::item:checked:selected {
                background-color: #1B3D50;
                color: #7CC9F3;
                border: 1px solid #52B8ED;
            }
            QMenu::separator {
                height: 1px;
                background-color: #34404C;
                margin: 6px 8px;
            }
            """
        )
        config_layout.addStretch()

        config_outer.addLayout(preset_row)
        config_outer.addLayout(config_layout)

        self.lbl_context_hint = QLabel()
        self.lbl_context_hint.setObjectName("ContextHintLabel")
        self.lbl_context_hint.setContentsMargins(0, 2, 0, 2)
        config_outer.addWidget(self.lbl_context_hint)

        layout.addWidget(config_bar)

        prog_row = QHBoxLayout()
        prog_row.setSpacing(8)
        self.batch_progress = QProgressBar()
        self.batch_progress.setFixedHeight(6)
        self.batch_progress.setTextVisible(False)
        self.batch_progress.setValue(0)
        prog_row.addWidget(self.batch_progress, 1)

        self.lbl_chunk_eta = QLabel("")
        self.lbl_chunk_eta.setStyleSheet("color: #3DAEE9; font-size: 11px; font-weight: 600;")
        self.lbl_chunk_eta.setVisible(False)
        prog_row.addWidget(self.lbl_chunk_eta)
        layout.addLayout(prog_row)

        # Area konten utama
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setHandleWidth(5)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setOpaqueResize(True)

        left_card = QFrame()
        left_card.setObjectName("CardFrame")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(10, 12, 10, 8)
        left_layout.setSpacing(8)

        self._dry_run_mode = False
        self.chip_bar = FilterChipBar()
        self.btn_select_ready = QPushButton()
        self.btn_select_ready.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_select_needs_check = QPushButton()
        self.btn_select_needs_check.setCursor(Qt.CursorShape.PointingHandCursor)
        left_layout.addWidget(self.chip_bar)

        tbl_header = QHBoxLayout()
        self.lbl_queue_summary = QLabel()
        self.lbl_queue_summary.setStyleSheet("color: #9AA5B1; font-size: 11px;")
        tbl_header.addStretch()
        tbl_header.addWidget(self.lbl_queue_summary)
        left_layout.addLayout(tbl_header)

        self.queue_table = QTableWidget(0, 5)
        hdr = self.queue_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.queue_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.queue_table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.queue_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.queue_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.queue_table.verticalHeader().setVisible(False)
        left_layout.addWidget(self.queue_table)

        self.main_splitter.addWidget(left_card)

        self.right_splitter = QSplitter(Qt.Orientation.Vertical)
        self.right_splitter.setHandleWidth(5)
        self.right_splitter.setChildrenCollapsible(False)
        self.right_splitter.setOpaqueResize(True)
        self.preview_panel = LivePreviewPanel()
        self.log_console = ConsoleLogWidget()
        self.right_splitter.addWidget(self.preview_panel)
        self.right_splitter.addWidget(self.log_console)
        self.right_splitter.setSizes([470, 0])
        self.log_console.setVisible(False)

        self.main_splitter.addWidget(self.right_splitter)
        self.main_splitter.setSizes([890, 520])

        layout.addWidget(self.main_splitter, 1)
        self.log_toggle_btn = QPushButton("Log")
        self.log_toggle_btn.setCheckable(True)
        self.log_toggle_btn.setChecked(False)
        self.log_toggle_btn.clicked.connect(self._toggle_log_panel)
        self.lbl_online_status = QLabel()
        self.lbl_online_status.setObjectName("OnlineStatusBadge")
        self.lbl_online_status.setContentsMargins(6, 0, 6, 0)
        self.statusBar().addPermanentWidget(self.lbl_online_status)
        self.statusBar().addPermanentWidget(self.log_toggle_btn)
        self.toggle_online_lyrics.toggled.connect(self._update_online_status_badge)
        self.toggle_online_subtitles.toggled.connect(self._update_online_status_badge)
        self._update_online_status_badge()
        return workspace

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Enter:
            mapping = {
                self.toggle_bilingual: "hint_bilingual",
                self.toggle_target_only: "hint_target_only",
                self.toggle_gpu_word_sync: "hint_karaoke",
                self.toggle_force_realign: "hint_force_realign",
                self.toggle_auto_generate: "hint_force_regen",
                self.toggle_auto_backup: "hint_auto_backup",
                self.toggle_extract_sub: "hint_extract_sub",
            }
            if obj in mapping:
                self._hint_key = mapping[obj]
                self.lbl_context_hint.setText(tr(self._hint_key))
        elif event.type() == QEvent.Type.Leave:
            self._hint_key = (
                "hint_default_lyrics" if self._current_mode == "lyrics" else "hint_default_movie"
            )
            self.lbl_context_hint.setText(tr(self._hint_key))
        return super().eventFilter(obj, event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.isMinimized():
            return
        if not hasattr(self, "_responsive_resize_timer"):
            self._responsive_resize_timer = QTimer(self)
            self._responsive_resize_timer.setSingleShot(True)
            self._responsive_resize_timer.timeout.connect(self._apply_responsive_layout)
        self._responsive_resize_timer.stop()
        self._responsive_resize_timer.start(100)

    def _apply_responsive_layout(self) -> None:
        """Menerapkan perubahan orientasi sekali per resize, bukan setiap notifikasi Qt."""
        if self.isMinimized():
            return
        width = max(0, self.width())
        if width <= 0:
            return

        desired_orientation = (
            Qt.Orientation.Vertical if width < 1100 else Qt.Orientation.Horizontal
        )
        if hasattr(self, "main_splitter"):
            if self.main_splitter.orientation() != desired_orientation:
                self.main_splitter.blockSignals(True)
                self.main_splitter.setOrientation(desired_orientation)
                self.main_splitter.blockSignals(False)
                if desired_orientation == Qt.Orientation.Vertical:
                    self.main_splitter.setSizes([max(260, self.main_splitter.height() // 2),
                                                 max(260, self.main_splitter.height() // 2)])
                else:
                    self.main_splitter.setSizes([max(500, width * 60 // 100),
                                                 max(320, width * 40 // 100)])

        if hasattr(self, "sidebar"):
            should_show = width >= 950
            if self.sidebar.isVisible() != should_show:
                self.sidebar.setVisible(should_show)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            if self.isMinimized():
                if hasattr(self, "_responsive_resize_timer"):
                    self._responsive_resize_timer.stop()

    def _toggle_log_panel(self, checked: bool) -> None:
        self.log_console.setVisible(checked)
        if checked:
            self.right_splitter.setSizes([470, 220])
        else:
            self.right_splitter.setSizes([470, 0])

    def _connect_signals(self) -> None:
        self.btn_tab_lyrics.clicked.connect(lambda: self.switch_mode("lyrics"))
        self.btn_tab_movie.clicked.connect(lambda: self.switch_mode("movie"))
        self.btn_mode_guide.clicked.connect(self.open_mode_guide)

        self.btn_lang_id.clicked.connect(lambda: self._switch_ui_lang("id"))
        self.btn_lang_en.clicked.connect(lambda: self._switch_ui_lang("en"))

        self.btn_menu_backup.clicked.connect(self.open_backup_manager)
        self.btn_menu_cache.clicked.connect(self.open_cache_viewer)
        self.btn_menu_settings.clicked.connect(self.open_settings_dialog)
        self.btn_doctor.clicked.connect(self.open_quick_doctor)
        self.btn_select_ready.clicked.connect(self._select_ready_rows)
        self.btn_select_needs_check.clicked.connect(self._select_needs_check_rows)

        self.btn_browse.clicked.connect(self.choose_folder)
        self.btn_subtitle_folder.clicked.connect(self.choose_subtitle_folder)
        self.btn_clear_sub_folder.clicked.connect(self.clear_subtitle_folder)
        self.input_folder.returnPressed.connect(self.scan_current_directory)
        self.input_filter.textChanged.connect(lambda _t: self._render_filtered_table())
        self.chip_bar.chip_selected.connect(lambda _k: self._render_filtered_table())

        self.combo_api_priority.currentIndexChanged.connect(self._on_api_priority_changed)
        self.queue_table.selectionModel().selectionChanged.connect(
            lambda _selected, _deselected: self._update_start_button_label()
        )
        self.toggle_bilingual.toggled.connect(self._on_bilingual_toggled)
        self.toggle_target_only.toggled.connect(self._on_target_only_toggled)
        self.btn_options.clicked.connect(self._open_options_menu)
        self._build_options_menu()
        self.queue_table.cellClicked.connect(self._on_table_row_clicked)
        self.queue_table.customContextMenuRequested.connect(self._show_row_context_menu)

        self.btn_start_batch.clicked.connect(
            lambda: self.start_batch(repair_only=False, generate_only=False)
        )
        self.btn_regenerate_batch.clicked.connect(
            lambda: self.start_batch(repair_only=False, generate_only=True)
        )
        self.btn_extract_softsub.clicked.connect(self.extract_softsub_selected)
        self.btn_repair_drift.clicked.connect(
            lambda: self.start_batch(repair_only=True, generate_only=False)
        )
        self.btn_safe_stop.clicked.connect(self.request_safe_stop)

        self.combo_preset.currentIndexChanged.connect(self._on_preset_changed)
        self.preview_panel.preview_log.connect(self.log_console.append_log)
        self.preview_panel.open_player_requested.connect(self._open_in_external_player)

    def _switch_ui_lang(self, lang: str) -> None:
        self.btn_lang_id.setChecked(lang == "id")
        self.btn_lang_en.setChecked(lang == "en")
        set_language(lang)

    def _on_language_changed(self, lang: str) -> None:
        self.btn_lang_id.setChecked(lang == "id")
        self.btn_lang_en.setChecked(lang == "en")
        self.retranslate_ui()
        self.log_console.append_log(tr("log_lang_switched"))

    def retranslate_ui(self) -> None:
        """Memperbarui seluruh teks UI secara langsung (live switch tanpa restart)."""
        is_lyrics = self._current_mode == "lyrics"
        self.setWindowTitle(tr("app_title"))
        self.lbl_app_sub.setText(tr("app_subtitle"))
        self.lbl_mode_hdr.setText(tr("mode_header"))
        self.lbl_util_hdr.setText(tr("util_header"))

        self.btn_tab_lyrics.setText(tr("mode_lyrics"))
        self.btn_tab_lyrics.setToolTip(tr("mode_lyrics_tip"))
        self.btn_tab_movie.setText(tr("mode_movie"))
        self.btn_tab_movie.setToolTip(tr("mode_movie_tip"))
        self.lbl_active_mode.setText(
            tr("mode_lyrics").strip() if is_lyrics else tr("mode_movie").strip()
        )
        self.btn_mode_guide.setToolTip(tr("guide_btn_tip"))
        self.btn_lang_id.setToolTip(tr("ui_lang_tip"))
        self.btn_lang_en.setToolTip(tr("ui_lang_tip"))

        self.btn_menu_backup.setText(tr("btn_backup_mgr"))
        self.btn_menu_backup.setToolTip(tr("btn_backup_mgr_tip"))
        self.btn_menu_cache.setText(tr("btn_cache_mgr"))
        self.btn_menu_cache.setToolTip(tr("btn_cache_mgr_tip"))
        self.btn_menu_settings.setText(tr("btn_settings"))
        self.btn_menu_settings.setToolTip(tr("btn_settings_tip"))
        self.btn_doctor.setText(tr("btn_doctor"))
        self.btn_doctor.setToolTip(tr("btn_doctor_tip"))
        self.btn_select_ready.setText(tr("btn_select_ready"))
        self.btn_select_ready.setToolTip(tr("btn_select_ready_tip"))
        self.btn_select_needs_check.setText(tr("btn_select_needs_check"))
        self.btn_select_needs_check.setToolTip(tr("btn_select_needs_check_tip"))

        self.lbl_cuda.setText(tr("gpu_ready") if self._cuda_ok else tr("gpu_cpu"))
        self.lbl_gpu_name.setToolTip(tr("gpu_tip"))
        self.lbl_whisper.setText(tr("whisper_label"))
        self.combo_whisper_model.setToolTip(tr("whisper_tip"))

        self.input_folder.setPlaceholderText(tr("folder_placeholder"))
        self.input_folder.setToolTip(tr("folder_tip"))
        self.btn_browse.setText(tr("btn_browse"))
        self.btn_browse.setToolTip(tr("btn_browse_tip"))
        if self._subtitle_folder:
            self.btn_subtitle_folder.setText(
                tr("btn_sub_folder_active", name=os.path.basename(self._subtitle_folder) or self._subtitle_folder)
            )
        else:
            self.btn_subtitle_folder.setText(tr("btn_sub_folder"))
        self.btn_subtitle_folder.setToolTip(tr("btn_sub_folder_tip"))
        self.btn_clear_sub_folder.setToolTip(tr("btn_sub_folder_clear_tip"))
        self.input_filter.setPlaceholderText(tr("filter_placeholder"))
        self.input_filter.setToolTip(tr("filter_tip"))

        self.btn_start_batch.setToolTip(tr("btn_start_batch_tip"))
        self.btn_regenerate_batch.setText(tr("btn_regenerate"))
        self.btn_regenerate_batch.setToolTip(tr("btn_regenerate_tip"))
        self.btn_extract_softsub.setText(tr("btn_extract_softsub"))
        self.btn_extract_softsub.setToolTip(tr("btn_extract_softsub_tip"))
        self.btn_repair_drift.setText(tr("btn_repair_drift"))
        self.btn_repair_drift.setToolTip(tr("btn_repair_drift_tip"))
        self.btn_safe_stop.setText(tr("btn_safe_stop"))
        self.btn_safe_stop.setToolTip(tr("btn_safe_stop_tip"))
        self.btn_options.setText(tr("btn_options"))
        self.btn_options.setToolTip(tr("btn_options_tip"))
        self._build_options_menu()

        self.lbl_preset.setText(tr("preset_label"))
        self.combo_preset.setToolTip(tr("preset_tip"))
        for idx_p, key_p in enumerate(("preset_auto", "preset_music_normal", "preset_phonk_slowed", "preset_movie_en", "preset_anime_jp", "preset_movie_auto", "preset_custom")):
            if idx_p < self.combo_preset.count():
                self.combo_preset.setItemText(idx_p, tr(key_p))
        self._update_preset_hint()
        self.toggle_bilingual.setText(tr("tgl_bilingual"))
        self.toggle_bilingual.setToolTip(tr("tgl_bilingual_tip"))
        src_labels = ["src_auto", "src_en", "src_ja", "src_ko", "src_zh", "src_id"]
        for i, key in enumerate(src_labels):
            if i < self.combo_src_lang.count():
                self.combo_src_lang.setItemText(i, tr(key))
        self.combo_src_lang.setToolTip(tr("src_tip"))
        tgt_labels = ["tgt_id", "tgt_en", "tgt_ja"]
        for i, key in enumerate(tgt_labels):
            if i < self.combo_tgt_lang.count():
                self.combo_tgt_lang.setItemText(i, tr(key))
        self.combo_tgt_lang.setToolTip(tr("tgt_tip"))
        self.combo_api_priority.setItemText(0, tr("api_auto"))
        self.combo_api_priority.setToolTip(tr("api_tip"))

        self.toggle_gpu_word_sync.setText(tr("tgl_karaoke"))
        self.toggle_gpu_word_sync.setToolTip(tr("tgl_karaoke_tip"))
        self.lbl_avg_tempo.setToolTip(tr("tempo_tip"))
        self.toggle_force_realign.setText(tr("tgl_force_realign"))
        self.toggle_force_realign.setToolTip(tr("tgl_force_realign_tip"))
        self.toggle_online_lyrics.setText(tr("tgl_online_lyrics"))
        self.toggle_online_lyrics.setToolTip(tr("tgl_online_lyrics_tip"))
        self.toggle_online_subtitles.setText(tr("tgl_online_subtitles"))
        self.toggle_online_subtitles.setToolTip(tr("tgl_online_subtitles_tip"))
        self.toggle_extract_sub.setText(tr("tgl_extract_sub"))
        self.toggle_extract_sub.setToolTip(tr("tgl_extract_sub_tip"))
        self.lbl_audio_track.setText(tr("lbl_audio_track"))
        self.combo_audio_track.setToolTip(tr("combo_audio_track_tip"))
        self.lbl_max_chars.setText(tr("lbl_max_chars"))
        self.spin_max_chars.setToolTip(tr("spin_max_chars_tip"))
        self.toggle_auto_backup.setText(tr("tgl_auto_backup"))
        self.toggle_auto_backup.setToolTip(tr("tgl_auto_backup_tip"))
        self.toggle_auto_generate.setText(tr("tgl_force_regen"))
        self.toggle_auto_generate.setToolTip(tr("tgl_force_regen_tip"))

        self._hint_key = "hint_default_lyrics" if is_lyrics else "hint_default_movie"
        self.lbl_context_hint.setText(tr(self._hint_key))

        self.toggle_target_only.setText(tr("tgl_target_only"))
        self.toggle_target_only.setToolTip(tr("tgl_target_only_tip"))
        self._update_start_button_label()
        self.chip_bar.retranslate()

        self.queue_table.setHorizontalHeaderLabels(
            [
                tr("col_name"),
                tr("col_media"),
                tr("col_model"),
                tr("col_lang_tempo"),
                tr("col_status"),
            ]
        )
        col_tips = [
            "col_name_tip",
            "col_media_tip",
            "col_model_tip",
            "col_lang_tempo_tip",
            "col_status_tip",
        ]
        for col, key in enumerate(col_tips):
            it = self.queue_table.horizontalHeaderItem(col)
            if it:
                it.setToolTip(tr(key))

        for row in range(self.queue_table.rowCount()):
            mb = self.queue_table.cellWidget(row, 2)
            if isinstance(mb, ModelBadgeButton):
                mb.refresh()
            badge = self.queue_table.cellWidget(row, 4)
            if isinstance(badge, StatusBadge):
                badge.retranslate()

        self.lbl_queue_summary.setText(
            tr("queue_summary_ctrl_a", shown=len(self._visible_items), total=len(self.library_index))
        )
        self.preview_panel.retranslate_ui()
        self.log_console.retranslate_ui()
        self._refresh_mode_segment_style()


    def _save_session_state(self) -> None:
        if self._current_mode == "lyrics":
            self._folder_lyrics = self.input_folder.text().strip() or self._folder_lyrics
        else:
            self._folder_movie = self.input_folder.text().strip() or self._folder_movie
        save_ui_config(
            {
                "last_mode": self._current_mode,
                "folder_lyrics": self._folder_lyrics,
                "folder_movie": self._folder_movie,
                "subtitle_folder": self._subtitle_folder,
                "audio_player_cmd": self._audio_player_cmd,
                "video_player_cmd": self._video_player_cmd,
                "desktop_notifications": self._desktop_notifications,
            }
        )

    def _on_preset_changed(self, _index: int) -> None:
        preset = self.combo_preset.currentData()
        if preset == "auto":
            self.combo_src_lang.setCurrentIndex(0)  # auto
            self.combo_tgt_lang.setCurrentIndex(self.combo_tgt_lang.findData("id"))
            if self._current_mode == "lyrics":
                self.combo_whisper_model.setCurrentIndex(0)  # small default; per-file override handled by model_selector
                self.toggle_bilingual.setChecked(True)
                self.toggle_gpu_word_sync.setChecked(True)
            else:
                self.combo_whisper_model.setCurrentIndex(1)  # large-v3-turbo
                self.toggle_bilingual.setChecked(True)
                self.toggle_extract_sub.setChecked(True)
        elif preset == "movie_en":
            if self._current_mode != "movie":
                self.switch_mode("movie")
            self.combo_whisper_model.setCurrentIndex(1)  # large-v3-turbo
            self.combo_src_lang.setCurrentIndex(self.combo_src_lang.findData("en"))
            self.combo_tgt_lang.setCurrentIndex(self.combo_tgt_lang.findData("id"))
            self.toggle_bilingual.setChecked(True)
            self.toggle_extract_sub.setChecked(True)
        elif preset == "movie_auto":
            if self._current_mode != "movie":
                self.switch_mode("movie")
            self.combo_whisper_model.setCurrentIndex(1)  # large-v3-turbo
            self.combo_src_lang.setCurrentIndex(0)  # auto
            self.combo_tgt_lang.setCurrentIndex(self.combo_tgt_lang.findData("id"))
            self.toggle_bilingual.setChecked(True)
            self.toggle_extract_sub.setChecked(True)
        elif preset == "anime_jp":
            if self._current_mode != "movie":
                self.switch_mode("movie")
            self.combo_whisper_model.setCurrentIndex(1)  # large-v3-turbo
            self.combo_src_lang.setCurrentIndex(self.combo_src_lang.findData("ja"))
            self.combo_tgt_lang.setCurrentIndex(self.combo_tgt_lang.findData("id"))
            self.toggle_bilingual.setChecked(True)
            self.toggle_extract_sub.setChecked(True)
        elif preset == "music_normal":
            if self._current_mode != "lyrics":
                self.switch_mode("lyrics")
            self.combo_whisper_model.setCurrentIndex(0)  # small
            self.combo_src_lang.setCurrentIndex(0)  # auto
            self.combo_tgt_lang.setCurrentIndex(self.combo_tgt_lang.findData("id"))
            self.toggle_bilingual.setChecked(True)
            self.toggle_gpu_word_sync.setChecked(True)
            self.toggle_force_realign.setChecked(False)
        elif preset == "phonk_slowed":
            if self._current_mode != "lyrics":
                self.switch_mode("lyrics")
            self.combo_whisper_model.setCurrentIndex(1)  # large-v3-turbo
            self.combo_src_lang.setCurrentIndex(0)  # auto
            self.toggle_bilingual.setChecked(False)
            self.toggle_gpu_word_sync.setChecked(True)
        self._update_preset_hint()

    def _update_preset_hint(self) -> None:
        preset = self.combo_preset.currentData()
        if preset:
            self.lbl_preset_hint.setText(tr(f"preset_recommend_{preset}", preset=preset))
            self.lbl_preset_hint.setToolTip(tr(f"preset_recommend_{preset}_tip", preset=preset))

    def _on_chunk_progress(self, cur: int, total: int, eta_sec: float) -> None:
        if total <= 0 or cur >= total:
            self.lbl_chunk_eta.setVisible(False)
            return
        mins, secs = divmod(int(round(max(0.0, eta_sec))), 60)
        eta_str = f"{mins}m {secs:02d}s" if mins else f"{secs}s"
        self.lbl_chunk_eta.setText(tr("chunk_progress_fmt", cur=cur, total=total, eta=eta_str))
        self.lbl_chunk_eta.setVisible(True)

    def _open_in_external_player(self, media_path: str, text_path: str) -> None:
        target = media_path if media_path and os.path.exists(media_path) else text_path
        if not target or not os.path.exists(target):
            return
        ext = os.path.splitext(target)[1].lower()
        is_video = ext in VIDEO_EXTENSIONS
        raw_cmd = (self._video_player_cmd if is_video else self._audio_player_cmd).strip()

        if not raw_cmd or raw_cmd.lower() == "default":
            cmd = ["xdg-open", target]
        else:
            parts = shlex.split(raw_cmd)
            exe_name = os.path.basename(parts[0]).lower()
            cmd = list(parts) + [target]
            if is_video and text_path and os.path.exists(text_path):
                sub_ext = os.path.splitext(text_path)[1].lower()
                if sub_ext in (".srt", ".ass", ".vtt"):
                    if "mpv" in exe_name or "vlc" in exe_name:
                        cmd.append(f"--sub-file={text_path}")
        try:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.log_console.append_log(f"[PLAYER] {' '.join(os.path.basename(c) for c in cmd[:2])} -> {os.path.basename(target)}")
        except OSError as exc:
            self.log_console.append_log(f"[ERROR] Gagal membuka player: {exc}")

    def _send_desktop_notification(self, sukses: int, digenerate: int, gagal: int, elapsed: float) -> None:
        if not self._desktop_notifications:
            return
        notify_bin = shutil.which("notify-send")
        if not notify_bin:
            return
        try:
            subprocess.Popen(
                [
                    notify_bin,
                    "-a",
                    "SyncLingo",
                    tr("notif_done_title"),
                    tr(
                        "notif_done_body",
                        ok=sukses,
                        gen=digenerate,
                        fail=gagal,
                        elapsed=format_duration_human(elapsed, get_language()),
                    ),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            pass

    def open_mode_guide(self) -> None:
        dlg = ModeGuideDialog(parent=self)
        dlg.exec()

    def _capture_mode_options(self) -> Dict[str, object]:
        return {
            "bilingual": self.toggle_bilingual.isChecked(),
            "target_only": self.toggle_target_only.isChecked(),
            "src_lang": self.combo_src_lang.currentIndex(),
            "tgt_lang": self.combo_tgt_lang.currentIndex(),
            "api": self.combo_api_priority.currentIndex(),
            "gpu_sync": self.toggle_gpu_word_sync.isChecked(),
            "force": self.toggle_force_realign.isChecked(),
            "online_lyrics": self.toggle_online_lyrics.isChecked(),
            "online_subtitles": self.toggle_online_subtitles.isChecked(),
            "opensubtitles_api_key": self._opensubtitles_api_key,
            "extract": self.toggle_extract_sub.isChecked(),
            "max_chars": self.spin_max_chars.value(),
            "auto_backup": self.toggle_auto_backup.isChecked(),
            "auto_generate": self.toggle_auto_generate.isChecked(),
        }

    def _restore_mode_options(self, options: Dict[str, object]) -> None:
        if not options:
            return
        self.toggle_bilingual.setChecked(bool(options.get("bilingual", True)))
        self.toggle_target_only.setChecked(bool(options.get("target_only", False)))
        self.combo_src_lang.setCurrentIndex(int(options.get("src_lang", 0)))
        self.combo_tgt_lang.setCurrentIndex(int(options.get("tgt_lang", 0)))
        self.combo_api_priority.setCurrentIndex(int(options.get("api", 0)))
        self.toggle_gpu_word_sync.setChecked(bool(options.get("gpu_sync", True)))
        self.toggle_force_realign.setChecked(bool(options.get("force", False)))
        self.toggle_online_lyrics.setChecked(bool(options.get("online_lyrics", False)))
        self.toggle_online_subtitles.setChecked(bool(options.get("online_subtitles", False)))
        self._update_online_status_badge()
        self._opensubtitles_api_key = str(options.get("opensubtitles_api_key", "") or "").strip()
        self.toggle_extract_sub.setChecked(bool(options.get("extract", True)))
        self.spin_max_chars.setValue(int(options.get("max_chars", 42)))
        self.toggle_auto_backup.setChecked(bool(options.get("auto_backup", True)))
        self.toggle_auto_generate.setChecked(bool(options.get("auto_generate", False)))

    def _sync_initial_mode_widgets(self) -> None:
        is_lyrics = self._current_mode == "lyrics"
        self.btn_tab_lyrics.setChecked(is_lyrics)
        self.btn_tab_movie.setChecked(not is_lyrics)
        self.btn_tab_lyrics.setIcon(
            get_ui_icon("lyrics_mode", "#3DAEE9" if is_lyrics else "#9AA5B1", 20)
        )
        self.btn_tab_movie.setIcon(
            get_ui_icon("movie_mode", "#3DAEE9" if not is_lyrics else "#9AA5B1", 20)
        )
        self.combo_whisper_model.setCurrentIndex(0 if is_lyrics else 1)
        self.dynamic_config_stack.setCurrentIndex(0 if is_lyrics else 1)
        self.btn_repair_drift.setVisible(False)
        self.btn_extract_softsub.setVisible(False)
        self.btn_subtitle_folder.setVisible(not is_lyrics)
        self.btn_clear_sub_folder.setVisible(not is_lyrics and bool(self._subtitle_folder))
        self.active_backup_manager = self.backup_manager if is_lyrics else self.movie_backup_manager
        self._hint_key = "hint_default_lyrics" if is_lyrics else "hint_default_movie"

    def switch_mode(self, mode: str) -> None:
        if self._batch_worker and self._batch_worker.isRunning():
            QMessageBox.warning(self, tr("msg_proc_running_title"), tr("msg_proc_running_body"))
            self.btn_tab_lyrics.setChecked(self._current_mode == "lyrics")
            self.btn_tab_movie.setChecked(self._current_mode == "movie")
            return
        if mode == self._current_mode:
            return
        self._stop_active_scan_worker()

        if self._current_mode == "lyrics":
            self._folder_lyrics = self.input_folder.text().strip() or self._folder_lyrics
            self._filter_lyrics = self.input_filter.text()
            self._lyrics_options = self._capture_mode_options()
            self._items_lyrics = list(self.library_index.all_items)
        else:
            self._folder_movie = self.input_folder.text().strip() or self._folder_movie
            self._filter_movie = self.input_filter.text()
            self._movie_options = self._capture_mode_options()
            self._items_movie = list(self.library_index.all_items)

        self._current_mode = mode
        is_lyrics = mode == "lyrics"
        self._restore_mode_options(self._lyrics_options if is_lyrics else self._movie_options)
        self._update_online_status_badge()

        self.btn_tab_lyrics.setChecked(is_lyrics)
        self.btn_tab_movie.setChecked(not is_lyrics)
        self.btn_tab_lyrics.setIcon(
            get_ui_icon("lyrics_mode", "#3DAEE9" if is_lyrics else "#9AA5B1", 20)
        )
        self.btn_tab_movie.setIcon(
            get_ui_icon("movie_mode", "#3DAEE9" if not is_lyrics else "#9AA5B1", 20)
        )

        # Default model otomatis: small untuk lirik, large-v3-turbo untuk film
        self.combo_whisper_model.setCurrentIndex(0 if is_lyrics else 1)

        self.dynamic_config_stack.setCurrentIndex(0 if is_lyrics else 1)
        self.btn_repair_drift.setVisible(False)
        self.btn_extract_softsub.setVisible(False)
        self.btn_subtitle_folder.setVisible(not is_lyrics)
        self.btn_clear_sub_folder.setVisible(not is_lyrics and bool(self._subtitle_folder))

        self.active_backup_manager = self.backup_manager if is_lyrics else self.movie_backup_manager
        self.input_folder.setText(self._folder_lyrics if is_lyrics else self._folder_movie)
        self.input_filter.setText(self._filter_lyrics if is_lyrics else self._filter_movie)
        restored_items = self._items_lyrics if is_lyrics else self._items_movie
        self.library_index.set_items(restored_items)
        self.chip_bar.set_counts(self.library_index.get_counts())
        self._render_filtered_table()
        self.retranslate_ui()
        self.scan_current_directory()

    def choose_folder(self) -> None:
        current = os.path.expanduser(self.input_folder.text().strip() or "~")
        selected = QFileDialog.getExistingDirectory(self, tr("btn_browse").strip(), current)
        if selected:
            self._stop_active_scan_worker()
            self.input_folder.setText(selected)
            self.scan_current_directory()

    def choose_subtitle_folder(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            tr("btn_sub_folder").strip(),
            os.path.expanduser(self._subtitle_folder or self.input_folder.text().strip() or "~"),
        )
        if selected:
            self._stop_active_scan_worker()
            self._subtitle_folder = selected
            self.btn_clear_sub_folder.setVisible(True)
            self.retranslate_ui()
            self.scan_current_directory()

    def clear_subtitle_folder(self) -> None:
        self._stop_active_scan_worker()
        self._subtitle_folder = ""
        self.btn_clear_sub_folder.setVisible(False)
        self.retranslate_ui()
        self.scan_current_directory()

    def _on_api_priority_changed(self) -> None:
        provider = self.combo_api_priority.currentData()
        self.translator.set_preferred_provider(provider)
        self.log_console.append_log(f"[API] Provider: {provider}")

    def _stop_active_scan_worker(self) -> None:
        worker = self._scan_worker
        self._scan_worker = None
        if worker is None:
            return
        worker.request_safe_stop()
        try:
            worker.scan_finished.disconnect(self._on_scan_finished)
        except (RuntimeError, TypeError):
            pass
        if worker.isRunning():
            self._retired_workers.append(worker)
            worker.finished.connect(
                lambda w=worker: self._retired_workers.remove(w)
                if w in self._retired_workers
                else None
            )
        worker.finished.connect(worker.deleteLater)

    def scan_current_directory(self) -> None:
        if self._batch_worker and self._batch_worker.isRunning():
            return
        if self._scan_worker and self._scan_worker.isRunning():
            return
        folder = self.input_folder.text().strip()
        if not folder:
            return
        self._scan_start_ms = 0
        self._scan_timer_mark = QTimer()
        self._scan_worker = ScanDirectoryWorker(
            base_folder=folder,
            mode=self._current_mode,
            filter_text="",
            backup_manager=self.active_backup_manager,
            subtitle_folder=self._subtitle_folder if self._current_mode == "movie" else "",
            parent=self,
        )
        self._scan_worker.log_emitted.connect(self.log_console.append_log)
        self._scan_worker.scan_finished.connect(self._on_scan_finished)
        self._scan_worker.start()

    def _on_scan_finished(self, items: List[Dict[str, str]]) -> None:
        self.library_index.set_items(items)
        avg_t = self.library_index.get_average_tempo()
        if avg_t is not None:
            self.lbl_avg_tempo.setText(f"~{avg_t:.1f} kar/dtk")
        else:
            self.lbl_avg_tempo.setText("—")
        self.chip_bar.set_counts(self.library_index.get_counts())
        self.log_console.append_log(tr("log_index_loaded", count=len(items), elapsed=0))
        self._render_filtered_table()

    def _render_filtered_table(self) -> None:
        """Menyaring dan menampilkan isi in-memory index secara instan (0 disk I/O)."""
        filtered = self.library_index.filter_items(
            chip=self.chip_bar.active_chip,
            query=self.input_filter.text(),
        )
        self._visible_items = filtered
        self.queue_table.setUpdatesEnabled(False)
        self.queue_table.setRowCount(len(filtered))
        self.lbl_queue_summary.setText(
            tr("queue_summary_ctrl_a", shown=len(filtered), total=len(self.library_index))
        )

        for row, item in enumerate(filtered):
            name_item = QTableWidgetItem(item["filename"])
            name_item.setToolTip(item["path"])
            self.queue_table.setItem(row, 0, name_item)

            media_item = QTableWidgetItem(item.get("media_status", ""))
            if item.get("media_path"):
                media_item.setToolTip(item["media_path"])
            media_item.setForeground(
                Qt.GlobalColor.cyan
                if any(
                    k in item.get("media_status", "")
                    for k in ("ditemukan", "cocok", "trek", "lirik tertanam")
                )
                else Qt.GlobalColor.gray
            )
            self.queue_table.setItem(row, 1, media_item)

            model_btn = ModelBadgeButton(
                recommended_model=item.get("recommended_model", "small"),
                reason=item.get("model_reason", ""),
                override_model=item.get("model_override", ""),
            )
            model_btn.override_changed.connect(
                lambda ov, p=item.get("path", ""): self.library_index.set_model_override(p, ov)
            )
            self.queue_table.setCellWidget(row, 2, model_btn)

            self.queue_table.setItem(row, 3, QTableWidgetItem(item.get("lang_tempo", "")))

            badge = StatusBadge(item.get("status", "Belum Diproses"))
            tip_text = self._status_tooltip_for_item(item)
            if tip_text:
                badge.setToolTip(tip_text)
            self.queue_table.setCellWidget(row, 4, badge)

        self._checked_paths_override = None
        if filtered:
            self.queue_table.selectRow(0)
            self._preview_row(0)
        self.queue_table.setUpdatesEnabled(True)

    def _status_tooltip_for_item(self, item: Dict[str, str]) -> str:
        status = item.get("status", "")
        if status in ("Siap Generate", "Ready to Generate", "Belum Ada Teks (Siap Generate)"):
            return tr("status_ready_generate_tip")
        if item.get("ignore_hallucination") == "1":
            return tr("status_ignored_tip")
        rep = item.get("repair_reason", "").strip()
        hal = item.get("hallucination_reason", "").strip()
        if rep and hal and hal not in rep:
            detail = f"{rep} | {hal}"
        else:
            detail = rep or hal
        if not detail:
            return ""
        if status in ("Perlu Cek", "Needs Check", "Perlu Repair", "Needs Repair"):
            return f"{tr('reason_needs_check')}: {detail}"
        return detail

    def _show_row_context_menu(self, pos) -> None:
        index = self.queue_table.indexAt(pos)
        if not index.isValid():
            return
        clicked_row = index.row()
        if not (0 <= clicked_row < len(self._visible_items)):
            return

        sel_model = self.queue_table.selectionModel()
        selected_rows = (
            sorted({idx.row() for idx in sel_model.selectedRows() if 0 <= idx.row() < len(self._visible_items)})
            if sel_model is not None
            else []
        )
        if clicked_row not in selected_rows:
            self.queue_table.selectRow(clicked_row)
            selected_rows = [clicked_row]

        selected_items = [self._visible_items[r] for r in selected_rows]
        multi = len(selected_rows) > 1
        suffix = f" ({len(selected_rows)})" if multi else ""
        item = self._visible_items[clicked_row]

        menu = QMenu(self)
        act_preview = menu.addAction(get_ui_icon("live_preview", "#3DAEE9", 16), tr("ctx_preview"))
        act_preview.setEnabled(not multi)
        act_diff = menu.addAction(get_ui_icon("repair_drift", "#1ABC9C", 16), tr("ctx_diff"))
        act_diff.setEnabled(not multi)
        act_regen = menu.addAction(
            get_ui_icon("gpu_cuda", "#F6B93B", 16), f"{tr('ctx_regen')}{suffix}"
        )
        act_extract = None
        act_strip_sub = None
        act_strip_lyrics = None
        softsub_rows = []
        emb_lyrics_rows = []
        if self._current_mode == "movie":
            softsub_rows = [r for r in selected_rows if self._visible_items[r].get("has_softsub") == "1"]
            ext_sfx = f" ({len(softsub_rows)})" if multi else ""
            act_extract = menu.addAction(
                get_ui_icon("movie_mode", "#1ABC9C", 16), f"{tr('ctx_extract')}{ext_sfx}"
            )
            act_extract.setEnabled(bool(softsub_rows))
            act_strip_sub = menu.addAction(
                get_ui_icon("repair_drift", "#E74C3C", 16), f"{tr('ctx_strip_softsub')}{ext_sfx}"
            )
            act_strip_sub.setEnabled(bool(softsub_rows))
        else:
            emb_lyrics_rows = [r for r in selected_rows if self._visible_items[r].get("has_embedded_lyrics") == "1"]
            emb_sfx = f" ({len(emb_lyrics_rows)})" if multi else ""
            act_strip_lyrics = menu.addAction(
                get_ui_icon("repair_drift", "#E74C3C", 16), f"{tr('ctx_strip_embedded_lyrics')}{emb_sfx}"
            )
            act_strip_lyrics.setEnabled(bool(emb_lyrics_rows))
        backup_rows = [r for r in selected_rows if self._visible_items[r].get("has_backup") == "1"]
        rest_sfx = f" ({len(backup_rows)})" if multi else ""
        act_restore = menu.addAction(
            get_ui_icon("backup_shield", "#1ABC9C", 16), f"{tr('ctx_restore')}{rest_sfx}"
        )
        act_restore.setEnabled(bool(backup_rows))
        menu.addSeparator()
        lang_menu = menu.addMenu(
            get_ui_icon("word_sync", "#3DAEE9", 16), f"{tr('ctx_force_lang')}{suffix}"
        )
        lang_actions = {}
        for code in ("AUTO", "EN", "ID", "JA", "KO"):
            lang_actions[lang_menu.addAction(code)] = code.lower()
        act_manual_lyrics = menu.addAction(
            get_ui_icon("lyrics_mode", "#F6B93B", 16), tr("ctx_manual_lyrics")
        )
        act_manual_lyrics.setEnabled(not multi)

        ignored_items = [it for it in selected_items if it.get("ignore_hallucination") == "1"]
        flagged_items = [
            it
            for it in selected_items
            if it.get("status") in ("Perlu Cek", "Needs Check", "Perlu Repair", "Needs Repair")
            or it.get("hallucination") == "1"
        ]
        act_mark_ok = None
        act_unmark_ok = None
        if flagged_items:
            mark_sfx = f" ({len(flagged_items)})" if multi else ""
            act_mark_ok = menu.addAction(
                get_ui_icon("backup_shield", "#1ABC9C", 16), f"{tr('ctx_mark_ok')}{mark_sfx}"
            )
        if ignored_items:
            unmark_sfx = f" ({len(ignored_items)})" if multi else ""
            act_unmark_ok = menu.addAction(
                get_ui_icon("backup_shield", "#F6B93B", 16), f"{tr('ctx_unmark_ok')}{unmark_sfx}"
            )
        menu.addSeparator()
        act_open_dir = menu.addAction(
            get_ui_icon("folder_scan", "#BDC3C7", 16), f"{tr('ctx_open_dir')}{suffix}"
        )

        chosen = menu.exec(self.queue_table.viewport().mapToGlobal(pos))
        if chosen is None:
            return
        if chosen == act_preview:
            self._preview_row(clicked_row)
        elif chosen == act_diff:
            self._preview_row(clicked_row)
            self.preview_panel.show_diff_tab()
        elif chosen == act_regen:
            if multi:
                self._generate_rows(selected_rows)
            else:
                self._generate_row(clicked_row)
        elif act_extract is not None and chosen == act_extract:
            if multi:
                softsub_targets = []
                for r in selected_rows:
                    it_src = self._visible_items[r]
                    if it_src.get("has_softsub") != "1":
                        continue
                    t_item = dict(it_src)
                    t_item["row"] = str(r)
                    t_item["current_status"] = t_item["status"]
                    t_item["original_path"] = t_item["path"]
                    softsub_targets.append(t_item)
                if softsub_targets:
                    self._launch_worker(softsub_targets, repair_only=False, generate_only=False, softsub_only=True)
            else:
                self.extract_softsub_selected(single_row=clicked_row)
        elif act_strip_sub is not None and chosen == act_strip_sub:
            strip_targets = []
            for r in softsub_rows:
                t_item = dict(self._visible_items[r])
                t_item["row"] = str(r)
                t_item["current_status"] = t_item["status"]
                t_item["original_path"] = t_item["path"]
                strip_targets.append(t_item)
            if strip_targets:
                ans = QMessageBox.question(
                    self,
                    tr("msg_confirm_strip_sub_title"),
                    tr("msg_confirm_strip_sub_body", count=len(strip_targets)),
                )
                if ans == QMessageBox.StandardButton.Yes:
                    self._launch_worker(strip_targets, repair_only=False, generate_only=False, softsub_only=False, strip_sub_only=True)
        elif act_strip_lyrics is not None and chosen == act_strip_lyrics:
            strip_targets = []
            for r in emb_lyrics_rows:
                t_item = dict(self._visible_items[r])
                t_item["row"] = str(r)
                t_item["current_status"] = t_item["status"]
                t_item["original_path"] = t_item["path"]
                strip_targets.append(t_item)
            if strip_targets:
                ans = QMessageBox.question(
                    self,
                    tr("msg_confirm_strip_lyrics_title"),
                    tr("msg_confirm_strip_lyrics_body", count=len(strip_targets)),
                )
                if ans == QMessageBox.StandardButton.Yes:
                    self._launch_worker(strip_targets, repair_only=False, generate_only=False, softsub_only=False, strip_lyrics_only=True)
        elif chosen == act_restore:
            if multi:
                self._restore_rows(selected_rows)
            else:
                self._restore_single_row(clicked_row)
        elif chosen in lang_actions:
            lang_code = lang_actions[chosen]
            for it in selected_items:
                dur_val = float(it.get("duration_sec") or 0.0)
                id_key = build_media_cache_key(it.get("path", ""), dur_val)
                save_file_override(id_key, forced_language=lang_code)
                it["forced_language"] = lang_code
                self.log_console.append_log(
                    tr(
                        "override_saved_log",
                        name=os.path.basename(it.get("path", "")),
                        detail=f"lang={lang_code.upper()}",
                    )
                )
        elif chosen == act_manual_lyrics and not multi:
            default_q = os.path.splitext(os.path.basename(item.get("path", "")))[0]
            text_val, ok = QInputDialog.getText(
                self,
                tr("manual_lyrics_title"),
                tr("manual_lyrics_prompt"),
                text=item.get("manual_lyric_candidate", default_q),
            )
            if ok and text_val.strip():
                dur_val = float(item.get("duration_sec") or 0.0)
                id_key = build_media_cache_key(item.get("path", ""), dur_val)
                save_file_override(id_key, manual_lyric_candidate=text_val.strip())
                item["manual_lyric_candidate"] = text_val.strip()
                self.log_console.append_log(
                    tr(
                        "override_saved_log",
                        name=os.path.basename(item.get("path", "")),
                        detail=f"manual={text_val.strip()}",
                    )
                )
        elif (act_mark_ok is not None and chosen == act_mark_ok) or (
            act_unmark_ok is not None and chosen == act_unmark_ok
        ):
            new_ignored = chosen == act_mark_ok
            target_list = flagged_items if new_ignored else ignored_items
            log_key = "mark_ok_saved_log" if new_ignored else "unmark_ok_saved_log"
            for it in target_list:
                dur_val = float(it.get("duration_sec") or 0.0)
                id_key = build_media_cache_key(it.get("path", ""), dur_val)
                save_file_override(id_key, ignore_hallucination="1" if new_ignored else "0")
                self.library_index.set_ignore_hallucination(it.get("path", ""), new_ignored)
                self.log_console.append_log(tr(log_key, name=os.path.basename(it.get("path", ""))))
            self.chip_bar.set_counts(self.library_index.get_counts())
            self._render_filtered_table()
        elif chosen == act_open_dir:
            seen_dirs = set()
            for it in selected_items:
                folder = os.path.dirname(it["path"])
                if folder and folder not in seen_dirs and os.path.isdir(folder):
                    seen_dirs.add(folder)
                    subprocess.Popen(
                        ["xdg-open", folder], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )

    def _on_bilingual_toggled(self, checked: bool) -> None:
        if checked and self.toggle_target_only.isChecked():
            self.toggle_target_only.blockSignals(True)
            self.toggle_target_only.setChecked(False)
            self.toggle_target_only.blockSignals(False)
        self._refresh_mode_segment_style()

    def _on_target_only_toggled(self, checked: bool) -> None:
        if checked and self.toggle_bilingual.isChecked():
            self.toggle_bilingual.blockSignals(True)
            self.toggle_bilingual.setChecked(False)
            self.toggle_bilingual.blockSignals(False)
        if checked:
            self._hint_key = "hint_target_only"
            self.lbl_context_hint.setText(tr(self._hint_key))
        self._refresh_mode_segment_style()

    def _refresh_mode_segment_style(self) -> None:
        if self.toggle_target_only.isChecked():
            border = "#F6B93B"
            background = "#241F18"
        elif self.toggle_bilingual.isChecked():
            border = "#1ABC9C"
            background = "#16231F"
        else:
            border = "#303944"
            background = "#161B21"
        self.mode_segment.setStyleSheet(
            f"""
            QFrame#ModeSegment {{
                background-color: {background};
                border: 1px solid {border};
                border-radius: 8px;
                padding: 3px;
            }}
            """
        )

    def _open_options_menu(self) -> None:
        self._build_options_menu()
        self.options_menu.popup(self.btn_options.mapToGlobal(self.btn_options.rect().bottomLeft()))

    def _build_options_menu(self) -> None:
        self.options_menu.clear()
        self.options_menu.setToolTipsVisible(True)

        self.options_menu.addSection(tr("opt_sec_lang"))
        src_menu = self.options_menu.addMenu(tr("opt_src_label"))
        src_menu.setToolTipsVisible(True)
        src_menu.menuAction().setToolTip(tr("src_tip"))
        for i in range(self.combo_src_lang.count()):
            text = self.combo_src_lang.itemText(i)
            data = self.combo_src_lang.itemData(i)
            act = src_menu.addAction(text)
            act.setCheckable(True)
            act.setChecked(self.combo_src_lang.currentData() == data)
            act.triggered.connect(lambda _c=False, d=data: self.combo_src_lang.setCurrentIndex(self.combo_src_lang.findData(d)))

        api_menu = self.options_menu.addMenu(tr("opt_api_label"))
        api_menu.setToolTipsVisible(True)
        api_menu.menuAction().setToolTip(tr("api_tip"))
        for i in range(self.combo_api_priority.count()):
            text = self.combo_api_priority.itemText(i)
            data = self.combo_api_priority.itemData(i)
            act = api_menu.addAction(text)
            act.setCheckable(True)
            act.setChecked(self.combo_api_priority.currentData() == data)
            act.triggered.connect(lambda _c=False, d=data: self.combo_api_priority.setCurrentIndex(self.combo_api_priority.findData(d)))

        self.options_menu.addSection(tr("opt_sec_sync"))
        if self._current_mode == "lyrics":
            act = self.options_menu.addAction(tr("tgl_karaoke"))
            act.setToolTip(tr("tgl_karaoke_tip"))
            act.setCheckable(True)
            act.setChecked(self.toggle_gpu_word_sync.isChecked())
            act.toggled.connect(self.toggle_gpu_word_sync.setChecked)

            act = self.options_menu.addAction(tr("tgl_force_realign"))
            act.setToolTip(tr("tgl_force_realign_tip"))
            act.setCheckable(True)
            act.setChecked(self.toggle_force_realign.isChecked())
            act.toggled.connect(self.toggle_force_realign.setChecked)

            act = self.options_menu.addAction(tr("tgl_online_lyrics"))
            act.setToolTip(tr("tgl_online_lyrics_tip"))
            act.setCheckable(True)
            act.setChecked(self.toggle_online_lyrics.isChecked())
            act.toggled.connect(self.toggle_online_lyrics.setChecked)
        else:
            act = self.options_menu.addAction(tr("tgl_extract_sub"))
            act.setToolTip(tr("tgl_extract_sub_tip"))
            act.setCheckable(True)
            act.setChecked(self.toggle_extract_sub.isChecked())
            act.toggled.connect(self.toggle_extract_sub.setChecked)

            os_label = (
                tr("tgl_online_subtitles")
                if self._has_opensubtitles_key()
                else tr("tgl_online_subtitles_need_key")
            )
            act = self.options_menu.addAction(os_label)
            act.setToolTip(tr("tgl_online_subtitles_tip"))
            act.setCheckable(True)
            act.setChecked(self.toggle_online_subtitles.isChecked())
            act.toggled.connect(self._on_online_subtitles_menu_toggled)

            track_menu = self.options_menu.addMenu(tr("lbl_audio_track"))
            for i in range(self.combo_audio_track.count()):
                text = self.combo_audio_track.itemText(i)
                data = self.combo_audio_track.itemData(i)
                act = track_menu.addAction(text)
                act.triggered.connect(lambda _c=False, d=data: self.combo_audio_track.setCurrentIndex(self.combo_audio_track.findData(d)))

            max_widget = QWidget()
            max_layout = QHBoxLayout(max_widget)
            max_layout.setContentsMargins(8, 4, 8, 4)
            max_layout.addWidget(QLabel(tr("lbl_max_chars")))
            menu_spin = QSpinBox(max_widget)
            menu_spin.setRange(24, 80)
            menu_spin.setValue(self.spin_max_chars.value())
            menu_spin.valueChanged.connect(self.spin_max_chars.setValue)
            max_layout.addWidget(menu_spin)
            max_action = QWidgetAction(self.options_menu)
            max_action.setDefaultWidget(max_widget)
            self.options_menu.addAction(max_action)

        self.options_menu.addSection(tr("opt_sec_safety"))
        act = self.options_menu.addAction(tr("tgl_auto_backup"))
        act.setToolTip(tr("tgl_auto_backup_tip"))
        act.setCheckable(True)
        act.setChecked(self.toggle_auto_backup.isChecked())
        act.toggled.connect(self.toggle_auto_backup.setChecked)

        act = self.options_menu.addAction(tr("tgl_force_regen"))
        act.setToolTip(tr("tgl_force_regen_tip"))
        act.setCheckable(True)
        act.setChecked(self.toggle_auto_generate.isChecked())
        act.toggled.connect(self.toggle_auto_generate.setChecked)

        act_dry = self.options_menu.addAction(tr("tgl_dry_run"))
        act_dry.setToolTip(tr("tgl_dry_run_tip"))
        act_dry.setCheckable(True)
        act_dry.setChecked(self._dry_run_mode)
        act_dry.toggled.connect(lambda checked: setattr(self, "_dry_run_mode", bool(checked)))

        self.options_menu.addSeparator()
        act = self.options_menu.addAction(tr("btn_repair_drift") if self._current_mode == "lyrics" else tr("btn_extract_softsub"))
        act.setToolTip(tr("btn_repair_drift_tip") if self._current_mode == "lyrics" else tr("btn_extract_softsub_tip"))
        act.triggered.connect(
            lambda: self.start_batch(repair_only=True, generate_only=False)
            if self._current_mode == "lyrics"
            else self.extract_softsub_selected()
        )

    def _update_start_button_label(self) -> None:
        sel_model = self.queue_table.selectionModel()
        count = len(sel_model.selectedRows()) if sel_model is not None else 0
        self.btn_start_batch.setText(format_start_process_label(count, get_language()))

    def _on_table_row_clicked(self, row: int, _col: int) -> None:
        self._preview_row(row)

    def _populate_audio_tracks_for_row(self, item: Dict[str, str]) -> None:
        if self._current_mode != "movie":
            return
        video_path = item.get("media_path", "") or item.get("path", "")
        if not video_path or os.path.splitext(video_path)[1].lower() not in VIDEO_EXTENSIONS:
            return
        tracks = probe_audio_tracks(video_path)
        self.combo_audio_track.clear()
        if not tracks:
            self.combo_audio_track.addItem(tr("audio_track_auto"), 0)
            return
        for t in tracks:
            title = f" ({t['title']})" if t.get("title") else ""
            label = tr("audio_track_item", idx=t["audio_index"], lang=t.get("lang", "und"), title=title)
            self.combo_audio_track.addItem(label, int(t["audio_index"]))

    def _preview_row(self, row: int) -> None:
        if 0 <= row < len(self._visible_items):
            item = self._visible_items[row]
            target_path = item["path"]
            stem, ext = os.path.splitext(target_path)
            if ext.lower() not in (".lrc", ".srt", ".ass"):
                if self._current_mode == "lyrics":
                    candidates = [f"{stem}.lrc"]
                else:
                    candidates = [f"{stem}.ass", f"{stem}.srt", f"{stem}.en.ass", f"{stem}.en.srt"]
                target_path = next((c for c in candidates if os.path.exists(c)), candidates[0])
            self.preview_panel.load_file_preview(
                target_path,
                item.get("media_path", ""),
                backup_manager=self.active_backup_manager,
                base_folder=self.input_folder.text().strip(),
            )
            self._populate_audio_tracks_for_row(item)

    def _restore_single_row(self, row: int) -> None:
        if not (0 <= row < len(self._visible_items)):
            return
        item = self._visible_items[row]
        base_folder = self.input_folder.text().strip()
        if self.active_backup_manager.restore_file(item["path"], base_folder):
            self.log_console.append_log(f"[RESTORE] {item['filename']}")
            self.scan_current_directory()
        else:
            QMessageBox.warning(self, tr("msg_backup_missing_title"), tr("msg_backup_missing_body"))

    def _restore_rows(self, rows: List[int]) -> None:
        base_folder = self.input_folder.text().strip()
        restored = 0
        for r in rows:
            if not (0 <= r < len(self._visible_items)):
                continue
            item = self._visible_items[r]
            if item.get("has_backup") != "1":
                continue
            if self.active_backup_manager.restore_file(item["path"], base_folder):
                self.log_console.append_log(f"[RESTORE] {item['filename']}")
                restored += 1
        if restored:
            self.scan_current_directory()
        else:
            QMessageBox.warning(self, tr("msg_backup_missing_title"), tr("msg_backup_missing_body"))

    def _generate_rows(self, rows: List[int]) -> None:
        targets: List[Dict[str, str]] = []
        needs_confirm = False
        for r in rows:
            if not (0 <= r < len(self._visible_items)):
                continue
            item = dict(self._visible_items[r])
            item["row"] = str(r)
            item["current_status"] = item["status"]
            item["original_path"] = item["path"]

            media_path = item.get("media_path", "")
            raw_ext = os.path.splitext(item["path"])[1].lower()
            if media_path and os.path.exists(media_path):
                item["media_path"] = media_path
            elif raw_ext in AUDIO_EXTENSIONS or raw_ext in VIDEO_EXTENSIONS:
                item["media_path"] = item["path"]
            else:
                continue
            if raw_ext in (".lrc",) + SUBTITLE_EXTENSIONS:
                needs_confirm = True
            targets.append(item)

        if not targets:
            QMessageBox.warning(self, tr("msg_no_media_title"), tr("msg_no_media_body"))
            return

        if needs_confirm:
            ans = QMessageBox.question(
                self,
                tr("msg_confirm_regen_title"),
                tr("msg_confirm_regen_batch", count=len(targets)),
            )
            if ans != QMessageBox.StandardButton.Yes:
                return

        self._generate_targets = targets
        self.start_batch(repair_only=False, generate_only=True)

    def _generate_row(self, row: int) -> None:
        if not (0 <= row < len(self._visible_items)):
            return
        item = dict(self._visible_items[row])
        item["row"] = str(row)
        item["current_status"] = item["status"]
        item["original_path"] = item["path"]

        media_path = item.get("media_path", "")
        raw_ext = os.path.splitext(item["path"])[1].lower()
        if media_path and os.path.exists(media_path):
            item["media_path"] = media_path
        elif raw_ext in AUDIO_EXTENSIONS or raw_ext in VIDEO_EXTENSIONS:
            item["media_path"] = item["path"]
        else:
            QMessageBox.warning(self, tr("msg_no_media_title"), tr("msg_no_media_body"))
            return

        if os.path.splitext(item["original_path"])[1].lower() in (".lrc",) + SUBTITLE_EXTENSIONS:
            ans = QMessageBox.question(
                self,
                tr("msg_confirm_regen_title"),
                tr("msg_confirm_regen_single", name=item["filename"]),
            )
            if ans != QMessageBox.StandardButton.Yes:
                return

        self._generate_targets = [item]
        self.start_batch(repair_only=False, generate_only=True)

    def extract_softsub_selected(self, single_row: Optional[int] = None) -> None:
        if self._batch_worker and self._batch_worker.isRunning():
            return
        if single_row is not None and 0 <= single_row < len(self._visible_items):
            item = dict(self._visible_items[single_row])
            item["row"] = str(single_row)
            item["current_status"] = item["status"]
            item["original_path"] = item["path"]
            targets = [item]
        else:
            targets = self._collect_checked_items(repair_only=False)

        if not targets:
            QMessageBox.information(self, tr("msg_empty_queue_title"), tr("msg_empty_queue_all"))
            return
        if single_row is not None and targets[0].get("has_softsub") != "1":
            QMessageBox.information(self, tr("msg_no_softsub_title"), tr("msg_no_softsub_body"))
            return
        self._launch_worker(targets, repair_only=False, generate_only=False, softsub_only=True)

    def _collect_checked_items(self, repair_only: bool = False) -> List[Dict[str, str]]:
        selected: List[Dict[str, str]] = []
        sel_model = self.queue_table.selectionModel()
        rows = sorted(idx.row() for idx in sel_model.selectedRows()) if sel_model is not None else []
        for row in rows:
            if 0 <= row < len(self._visible_items):
                item = dict(self._visible_items[row])
                item["row"] = str(row)
                item["current_status"] = item["status"]
                item["original_path"] = item["path"]
                if (
                    repair_only
                    and item["status"] not in ("Perlu Repair", "Needs Repair")
                    and not self.toggle_force_realign.isChecked()
                ):
                    continue
                selected.append(item)
        return selected

    def start_batch(self, repair_only: bool = False, generate_only: bool = False) -> None:
        if self._batch_worker and self._batch_worker.isRunning():
            return

        # Toggle bawah 'Paksa Generate Ulang' hanya berlaku untuk tombol Mulai Proses Massal
        effective_generate_only = generate_only or (
            not repair_only and self.toggle_auto_generate.isChecked()
        )

        if generate_only and self._generate_targets:
            targets = list(self._generate_targets)
            self._generate_targets = []
        else:
            targets = self._collect_checked_items(repair_only=repair_only)
            if not targets and generate_only:
                selected_rows = sorted({idx.row() for idx in self.queue_table.selectedIndexes()})
                for row in selected_rows:
                    if 0 <= row < len(self._visible_items):
                        item = dict(self._visible_items[row])
                        item["row"] = str(row)
                        item["current_status"] = item["status"]
                        item["original_path"] = item["path"]
                        targets.append(item)

        if not targets:
            msg = tr("msg_empty_queue_repair") if repair_only else tr("msg_empty_queue_all")
            QMessageBox.information(self, tr("msg_empty_queue_title"), msg)
            return

        if effective_generate_only and not generate_only:
            ans = QMessageBox.question(
                self,
                tr("msg_confirm_regen_title"),
                tr("msg_confirm_regen_batch", count=len(targets)),
            )
            if ans != QMessageBox.StandardButton.Yes:
                return

        self._launch_worker(
            targets,
            repair_only=repair_only,
            generate_only=effective_generate_only,
            softsub_only=False,
        )

    def _launch_worker(
        self,
        targets: List[Dict[str, str]],
        repair_only: bool,
        generate_only: bool,
        softsub_only: bool,
        strip_sub_only: bool = False,
        strip_lyrics_only: bool = False,
    ) -> None:
        config = {
            "mode": self._current_mode,
            "base_folder": self.input_folder.text().strip(),
            "repair_only": repair_only,
            "dry_run": bool(getattr(self, "_dry_run_mode", False)),
            "generate_only": generate_only,
            "extract_softsub_only": softsub_only,
            "strip_softsub_only": strip_sub_only,
            "strip_embedded_lyrics_only": strip_lyrics_only,
            "whisper_model": self.combo_whisper_model.currentData() or "small",
            "device": self._device,
            "source_lang": self.combo_src_lang.currentData(),
            "target_lang": self.combo_tgt_lang.currentData(),
            "enable_bilingual": self.toggle_bilingual.isChecked(),
            "target_only": self.toggle_target_only.isChecked(),
            "use_gpu_word_sync": self.toggle_gpu_word_sync.isChecked(),
            "lrc_profile": "bilingual_lengkap" if self.toggle_gpu_word_sync.isChecked() else "lrc_standar",
            "force_realign": self.toggle_force_realign.isChecked(),
            "enable_online_lyrics": self.toggle_online_lyrics.isChecked(),
            "enable_online_subtitles": self.toggle_online_subtitles.isChecked(),
            "opensubtitles_api_key": self._opensubtitles_api_key,
            "auto_backup": self.toggle_auto_backup.isChecked(),
            "extract_embedded": self.toggle_extract_sub.isChecked(),
            "max_chars_per_line": self.spin_max_chars.value(),
            "audio_track_index": int(self.combo_audio_track.currentData() or 0),
            "model_overrides": self.library_index.get_override_map(),
        }

        self._set_running_ui_state(True)
        self.batch_progress.setRange(0, len(targets))
        self.batch_progress.setValue(0)

        self._batch_worker = BatchProcessWorker(
            items=targets,
            config=config,
            lrc_engine=self.lrc_engine,
            srt_engine=self.srt_engine,
            gpu_aligner=self.gpu_aligner,
            parent=self,
        )
        self._batch_worker.log_emitted.connect(self.log_console.append_log)
        self._batch_worker.file_started.connect(self._on_worker_file_started)
        self._batch_worker.file_finished.connect(self._on_worker_file_finished)
        self._batch_worker.progress_updated.connect(self._on_worker_progress)
        self._batch_worker.chunk_progress.connect(self._on_chunk_progress)
        self._batch_worker.batch_completed.connect(self._on_worker_completed)
        self._batch_worker.start()

    def request_safe_stop(self) -> None:
        if self._batch_worker and self._batch_worker.isRunning():
            self.btn_safe_stop.setEnabled(False)
            self.btn_safe_stop.setText(
                "Menghentikan..." if get_language() == "id" else "Stopping..."
            )
            self._batch_worker.request_safe_stop()

    def _set_running_ui_state(self, running: bool) -> None:
        self.btn_start_batch.setEnabled(not running)
        self.btn_regenerate_batch.setEnabled(not running)
        self.btn_extract_softsub.setEnabled(not running)
        self.btn_repair_drift.setEnabled(not running)
        self.btn_browse.setEnabled(not running)
        self.input_folder.setEnabled(not running)
        self.input_filter.setEnabled(not running)
        self.btn_tab_lyrics.setEnabled(not running)
        self.btn_tab_movie.setEnabled(not running)
        self.btn_subtitle_folder.setEnabled(not running)
        self.btn_clear_sub_folder.setEnabled(not running)
        self.toggle_auto_generate.setEnabled(not running)
        self.btn_safe_stop.setEnabled(running)
        self.btn_safe_stop.setText(tr("btn_safe_stop"))

    def _on_worker_file_started(self, row: int, _path: str) -> None:
        if not 0 <= row < self.queue_table.rowCount():
            return
        badge = self.queue_table.cellWidget(row, 4)
        if isinstance(badge, StatusBadge):
            badge.set_status("Memproses...")
        item = self.queue_table.item(row, 1)
        if item is not None:
            self.queue_table.scrollToItem(item)

    def _on_worker_file_finished(self, row: int, path: str, new_status: str) -> None:
        if not 0 <= row < self.queue_table.rowCount():
            return
        if 0 <= row < len(self._visible_items):
            old_path = self._visible_items[row]["path"]
            self._visible_items[row]["status"] = new_status
            if path and os.path.exists(path):
                self._visible_items[row]["path"] = path
            base_folder = self.input_folder.text().strip()
            target_p = self._visible_items[row]["path"]
            bkp_p = self.active_backup_manager.get_backup_path(target_p, base_folder) if base_folder else ""
            if bkp_p and os.path.exists(bkp_p):
                self._visible_items[row]["has_backup"] = "1"
        badge = self.queue_table.cellWidget(row, 4)
        if isinstance(badge, StatusBadge):
            badge.set_status(new_status)
            if 0 <= row < len(self._visible_items):
                tip_text = self._status_tooltip_for_item(self._visible_items[row])
                badge.setToolTip(tip_text)
            self.library_index.update_item_status(
                old_path,
                path,
                new_status,
                self.toggle_auto_backup.isChecked(),
                mode=self._current_mode,
            )
            self.chip_bar.set_counts(self.library_index.get_counts())

        selected_rows = {idx.row() for idx in self.queue_table.selectedIndexes()}
        if row in selected_rows:
            self._preview_row(row)

    def _on_worker_progress(self, current: int, total: int) -> None:
        self.batch_progress.setRange(0, max(1, total))
        self.batch_progress.setValue(current)

    def _on_worker_completed(
        self,
        sukses: int,
        gagal: int,
        elapsed: float,
        digenerate: int,
        dilewati: int,
        alasan_gagal: list,
        failed_items: list,
        fallback_lines: int = 0,
    ) -> None:
        self._set_running_ui_state(False)
        self.lbl_chunk_eta.setVisible(False)
        self._batch_worker = None
        self._send_desktop_notification(sukses, digenerate, gagal, elapsed)
        total = sukses + digenerate + dilewati + gagal
        elapsed_fmt = format_duration_human(elapsed, get_language())
        self.log_console.append_log(
            f"[SELESAI] Total: {total} | OK: {sukses} | Gen: {digenerate} | "
            f"Skip: {dilewati} | Fail: {gagal} | {elapsed_fmt}"
        )
        if self._closing:
            self._close_after_worker = True
            self.close()
            return

        dlg = BatchSummaryDialog(
            total=total,
            sukses=sukses,
            digenerate=digenerate,
            dilewati=dilewati,
            gagal=gagal,
            elapsed=elapsed,
            alasan_gagal=[str(x) for x in alasan_gagal],
            fallback_lines=fallback_lines,
            parent=self,
        )
        dlg.exec()

        if dlg.reselect_failed_requested and failed_items:
            failed_paths = {str(it.get("path", "")) for it in failed_items if it.get("path")}
            self._checked_paths_override = failed_paths
        # Segarkan dari in-memory index yang sudah terkunci (aligned_verified=True),
        # jangan re-scan dari cache lama yang dapat menimpa status GPU Aligned kembali ke Perlu Cek.
        for item in self.library_index.all_items:
            if item.get("aligned_verified") == "1":
                rechecked = enrich_item_metadata(dict(item), mode=self._current_mode)
                item.update(rechecked)
        self.chip_bar.set_counts(self.library_index.get_counts())
        self._render_filtered_table()
        self._update_start_button_label()

    def open_backup_manager(self) -> None:
        dlg = BackupManagerDialog(
            self.active_backup_manager, self.input_folder.text().strip(), parent=self
        )
        dlg.exec()
        if dlg.restored_count > 0:
            self.log_console.append_log(f"[BACKUP] Restored {dlg.restored_count} files.")
            self.scan_current_directory()

    def open_cache_viewer(self) -> None:
        dlg = CacheViewerDialog(self.translator, parent=self)
        dlg.exec()

    def _has_opensubtitles_key(self) -> bool:
        return bool(
            (self._opensubtitles_api_key or "").strip()
            or os.environ.get("OPENSUBTITLES_API_KEY", "").strip()
        )

    def _update_online_status_badge(self) -> None:
        if not hasattr(self, "lbl_online_status"):
            return
        if self._current_mode == "lyrics":
            if self.toggle_online_lyrics.isChecked():
                label, color = "LRCLIB: ON", "#4ECDC4"
            else:
                label, color = "Offline", "#7F8C8D"
        else:
            if self.toggle_online_subtitles.isChecked():
                if self._has_opensubtitles_key():
                    label, color = "OpenSubtitles: ON", "#4ECDC4"
                else:
                    label, color = "OpenSubtitles: NO KEY", "#F6B93B"
            else:
                label, color = "Offline", "#7F8C8D"
        self.lbl_online_status.setText(label)
        self.lbl_online_status.setStyleSheet(
            f"font-size: 11px; font-weight: 600; color: {color}; padding: 1px 6px;"
        )

    def _on_online_subtitles_menu_toggled(self, checked: bool) -> None:
        self.toggle_online_subtitles.setChecked(checked)
        if checked and not self._has_opensubtitles_key():
            msg = QMessageBox(self)
            msg.setIcon(QMessageBox.Icon.Information)
            msg.setWindowTitle(tr("dlg_os_key_title"))
            msg.setText(tr("dlg_os_key_body"))
            btn_open = msg.addButton(tr("dlg_os_key_open_settings"), QMessageBox.ButtonRole.AcceptRole)
            msg.addButton(tr("dlg_os_key_later"), QMessageBox.ButtonRole.RejectRole)
            msg.exec()
            if msg.clickedButton() is btn_open:
                self.open_settings_dialog(focus_opensubtitles_key=True)

    def open_quick_doctor(self) -> None:
        dlg = QuickDoctorDialog(
            opensubtitles_enabled=self.toggle_online_subtitles.isChecked(),
            opensubtitles_api_key=self._opensubtitles_api_key,
            online_lyrics_enabled=self.toggle_online_lyrics.isChecked(),
            parent=self,
        )
        dlg.exec()

    def _select_rows_matching(self, statuses: Set[str]) -> None:
        sel_model = self.queue_table.selectionModel()
        if sel_model is None:
            return
        self.queue_table.clearSelection()
        first_row = None
        for row, item in enumerate(self._visible_items):
            if item.get("status", "") in statuses:
                idx = self.queue_table.model().index(row, 0)
                sel_model.select(
                    idx,
                    QItemSelectionModel.SelectionFlag.Select
                    | QItemSelectionModel.SelectionFlag.Rows,
                )
                if first_row is None:
                    first_row = row
        self._update_start_button_label()
        if first_row is not None:
            self.queue_table.scrollTo(self.queue_table.model().index(first_row, 0))

    def _select_ready_rows(self) -> None:
        self._select_rows_matching({
            "Belum Ada Teks (Siap Generate)",
            "Siap Generate",
            "Ready to Generate",
            "Belum Diproses",
            "Unprocessed",
            "Siap Ekstrak",
            "Ready to Extract",
        })

    def _select_needs_check_rows(self) -> None:
        self._select_rows_matching({
            "Perlu Cek",
            "Needs Check",
            "Perlu Repair",
            "Needs Repair",
        })

    def open_settings_dialog(self, focus_opensubtitles_key: bool = False) -> None:
        dlg = SettingsDialog(
            self.translator,
            self.gpu_aligner,
            current_device=self._device,
            audio_player_cmd=self._audio_player_cmd,
            video_player_cmd=self._video_player_cmd,
            desktop_notifications=self._desktop_notifications,
            opensubtitles_api_key=self._opensubtitles_api_key,
            focus_opensubtitles_key=focus_opensubtitles_key,
            parent=self,
        )
        if dlg.exec():
            self._device = dlg.selected_device
            self._audio_player_cmd = dlg.audio_player_cmd
            self._video_player_cmd = dlg.video_player_cmd
            self._desktop_notifications = dlg.desktop_notifications
            self._opensubtitles_api_key = dlg.opensubtitles_api_key
            self._update_online_status_badge()
            self._save_session_state()
            idx = self.combo_api_priority.findData(self.translator.preferred_provider)
            if idx >= 0:
                self.combo_api_priority.setCurrentIndex(idx)
            self.log_console.append_log(
                f"[SETTINGS] Device={self._device}, API={self.translator.preferred_provider}, Drift={self.gpu_aligner.drift_threshold}s"
            )

    def closeEvent(self, event) -> None:
        self.preview_panel.stop_preview_audio()
        self._closing = True
        active_scan = self._scan_worker
        self._stop_active_scan_worker()
        pending_workers = list(self._retired_workers)
        if active_scan is not None and active_scan not in pending_workers:
            pending_workers.append(active_scan)
        for worker in pending_workers:
            try:
                if worker.isRunning():
                    worker.wait(3000)
            except RuntimeError:
                pass
        if self._close_after_worker:
            self.gpu_aligner.unload_model()
            event.accept()
            return
        if self._batch_worker and self._batch_worker.isRunning():
            ans = QMessageBox.question(
                self, tr("msg_proc_running_title"), tr("msg_close_confirm")
            )
            if ans != QMessageBox.StandardButton.Yes:
                self._closing = False
                event.ignore()
                return
            self._batch_worker.request_safe_stop()
            event.ignore()
            return
        self._save_session_state()
        self.gpu_aligner.unload_model()
        event.accept()
