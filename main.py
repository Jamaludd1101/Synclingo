import multiprocessing
"""
Entry point aplikasi desktop Linux SyncLingo (PySide6 / Qt6)
dengan tema KDE Plasma Breeze Dark (#12161B / #1E242B / #3DAEE9 / #1ABC9C / #F6B93B).
Dirancang untuk cold-start instan (< 1 detik) tanpa memuat PyTorch/Whisper di startup.

Cara menjalankan di CachyOS:
    ~/.venv-lrc/bin/python ~/02_kode/synclingo/main.py
"""

import atexit
import faulthandler
import os
import sys

# Mencegah fragmentasi alokasi VRAM pada GPU CUDA berkapasitas terbatas (RTX 3050).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Pesan HarfBuzz/OpenType ini hanya diagnostik font dan tidak menandakan crash.
os.environ.setdefault("QT_LOGGING_RULES", "qt.text.font.db.warning=false")

LOG_DIR = os.path.join(os.path.expanduser("~"), ".config", "synclingo")
os.makedirs(LOG_DIR, exist_ok=True)
CRASH_LOG_PATH = os.path.join(LOG_DIR, "crash_native.log")
_crash_fp = open(CRASH_LOG_PATH, "a", encoding="utf-8")
faulthandler.enable(file=_crash_fp, all_threads=True)


def _close_crash_log() -> None:
    try:
        faulthandler.disable()
    except Exception:
        pass
    try:
        _crash_fp.close()
    except Exception:
        pass


atexit.register(_close_crash_log)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_PARENT = os.path.dirname(PROJECT_ROOT)
if PROJECT_PARENT not in sys.path:
    sys.path.insert(0, PROJECT_PARENT)

from PySide6.QtWidgets import QApplication

if __package__:
    from .ui.main_window import SyncLingoMainWindow
    from .ui.icons import get_app_icon
else:
    from synclingo.ui.main_window import SyncLingoMainWindow
    from synclingo.ui.icons import get_app_icon

BREEZE_DARK_QSS = """
QMainWindow, QWidget {
    background-color: #12161B;
    color: #EFF0F1;
    font-family: "Noto Sans", "Inter", "Segoe UI", sans-serif;
    font-size: 12px;
}

QFrame#SidebarFrame {
    background-color: #171C22;
    border-right: 1px solid #2E3640;
}

QFrame#CardFrame {
    background-color: #1E242B;
    border: 1px solid #2E3640;
    border-radius: 8px;
}

QFrame#LangSwitcherFrame {
    background-color: #1A2027;
    border: 1px solid #2E3640;
    border-radius: 6px;
}

QLabel#ContextHintLabel {
    color: #8C9BA5;
    font-size: 11px;
    padding-left: 2px;
}

QPushButton {
    background-color: #252C35;
    color: #EFF0F1;
    border: 1px solid #2E3640;
    border-radius: 6px;
    padding: 5px 11px;
}

QPushButton:hover {
    background-color: #2C3540;
    border-color: #3DAEE9;
}

QPushButton:disabled {
    background-color: #1A1F25;
    color: #5C6773;
    border-color: #252B33;
}

QPushButton#GuideIconButton {
    background-color: #1E242B;
    color: #3DAEE9;
    border: 1px solid #2E4E68;
    border-radius: 12px;
    padding: 0px;
    font-size: 12px;
    font-weight: 700;
}

QPushButton#GuideIconButton:hover {
    background-color: #163244;
    border-color: #3DAEE9;
}

QPushButton#LangToggleButton {
    background-color: transparent;
    color: #8C9BA5;
    border: none;
    border-radius: 4px;
    padding: 3px 9px;
    font-size: 11px;
    font-weight: 700;
}

QPushButton#LangToggleButton:checked {
    background-color: #3DAEE9;
    color: #12161B;
}

QPushButton#FilterChip {
    background-color: #171C22;
    color: #9AA5B1;
    border: 1px solid #2E3640;
    border-radius: 12px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}

QPushButton#FilterChip:hover {
    border-color: #3DAEE9;
    color: #EFF0F1;
}

QPushButton#FilterChip:checked {
    background-color: #163244;
    border: 1px solid #3DAEE9;
    color: #3DAEE9;
}

QPushButton#ModeTabButton {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 9px 12px;
    text-align: left;
    font-size: 13px;
    font-weight: 600;
    color: #9AA5B1;
}

QPushButton#ModeTabButton:hover {
    background-color: #1E242B;
    color: #EFF0F1;
}

QPushButton#ModeTabButton:checked {
    background-color: #163244;
    border: 1px solid #3DAEE9;
    color: #3DAEE9;
}

QPushButton#UtilityButton {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 7px 10px;
    text-align: left;
    color: #BDC3C7;
}

QPushButton#UtilityButton:hover {
    background-color: #1E242B;
    color: #EFF0F1;
}

QPushButton#PrimaryButton {
    background-color: #3DAEE9;
    color: #12161B;
    border: 1px solid #3DAEE9;
    font-weight: 700;
    padding: 6px 13px;
}

QPushButton#PrimaryButton:hover {
    background-color: #52B8ED;
}

QPushButton#WarningButton {
    background-color: #F6B93B;
    color: #12161B;
    border: 1px solid #F6B93B;
    font-weight: 700;
    padding: 6px 13px;
}

QPushButton#WarningButton:hover {
    background-color: #F8C456;
}

QPushButton#DangerButton {
    background-color: #381C20;
    color: #E74C3C;
    border: 1px solid #7A2E37;
    font-weight: 600;
    padding: 6px 11px;
}

QPushButton#DangerButton:hover:enabled {
    background-color: #4D242A;
    border-color: #E74C3C;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #12161B;
    color: #EFF0F1;
    border: 1px solid #2E3640;
    border-radius: 6px;
    padding: 4px 8px;
}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #3DAEE9;
}

QComboBox::drop-down {
    border: none;
    width: 20px;
}

QComboBox QAbstractItemView {
    background-color: #1E242B;
    color: #EFF0F1;
    border: 1px solid #2E3640;
    selection-background-color: #163244;
    selection-color: #3DAEE9;
}

QTabWidget::pane {
    border: 1px solid #2E3640;
    border-radius: 6px;
    background-color: #12161B;
}

QTabBar::tab {
    background-color: #1A2027;
    color: #9AA5B1;
    border: 1px solid #2E3640;
    border-bottom: none;
    padding: 5px 12px;
    margin-right: 2px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    font-size: 11px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #12161B;
    color: #3DAEE9;
    border-color: #3DAEE9;
}

QMenu {
    background-color: #1E242B;
    color: #EFF0F1;
    border: 1px solid #2E3640;
    border-radius: 6px;
    padding: 4px;
}

QMenu::item {
    padding: 6px 14px;
    border-radius: 4px;
}

QMenu::item:selected {
    background-color: #163244;
    color: #3DAEE9;
}

QTableWidget {
    background-color: #161B21;
    alternate-background-color: #1A2027;
    color: #EFF0F1;
    gridline-color: #252C34;
    border: 1px solid #2E3640;
    border-radius: 6px;
    selection-background-color: #163244;
    selection-color: #EFF0F1;
}

QHeaderView::section {
    background-color: #1E242B;
    color: #9AA5B1;
    border: none;
    border-bottom: 1px solid #2E3640;
    border-right: 1px solid #252C34;
    padding: 5px 8px;
    font-weight: 600;
    font-size: 11px;
}

QPlainTextEdit {
    background-color: #12161B;
    color: #EFF0F1;
    border: 1px solid #2E3640;
    border-radius: 6px;
    padding: 8px;
}

QProgressBar {
    background-color: #1E242B;
    border: 1px solid #2E3640;
    border-radius: 3px;
}

QProgressBar::chunk {
    background-color: #3DAEE9;
    border-radius: 2px;
}

QGroupBox {
    border: 1px solid #2E3640;
    border-radius: 8px;
    margin-top: 10px;
    padding-top: 12px;
    font-weight: 600;
    color: #3DAEE9;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}

QSplitter::handle {
    background-color: #2E3640;
}

QScrollBar:vertical {
    background-color: #12161B;
    width: 10px;
    border-radius: 5px;
}

QScrollBar::handle:vertical {
    background-color: #2E3640;
    min-height: 24px;
    border-radius: 5px;
}

QScrollBar::handle:vertical:hover {
    background-color: #3DAEE9;
}

QToolTip {
    background-color: #1E242B;
    color: #EFF0F1;
    border: 1px solid #3DAEE9;
    border-radius: 4px;
    padding: 5px 8px;
    font-size: 11px;
}
"""


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("SyncLingo")
    app.setOrganizationName("SyncLingo")
    app.setWindowIcon(get_app_icon(64))
    app.setStyleSheet(BREEZE_DARK_QSS)

    window = SyncLingoMainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
