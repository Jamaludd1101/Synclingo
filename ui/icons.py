"""
Aset vektor SVG ikon utama aplikasi SyncLingo (squircle KDE Plasma / macOS style)
serta 12 ikon antarmuka internal 24x24px dengan ketebalan garis 2px.
"""

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

APP_ICON_SVG = """<svg width="128" height="128" viewBox="0 0 128 128" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="128" y2="128" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#1E242B"/>
      <stop offset="100%" stop-color="#12161B"/>
    </linearGradient>
    <linearGradient id="waveGrad" x1="20" y1="64" x2="64" y2="64" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#3DAEE9"/>
      <stop offset="100%" stop-color="#1ABC9C"/>
    </linearGradient>
  </defs>
  <rect x="6" y="6" width="116" height="116" rx="28" fill="url(#bgGrad)" stroke="#2E3640" stroke-width="3"/>
  <path d="M22 64V52M30 76V40M38 86V30M46 72V44M54 64V54" stroke="url(#waveGrad)" stroke-width="4.5" stroke-linecap="round"/>
  <circle cx="64" cy="64" r="11" fill="#12161B" stroke="#3DAEE9" stroke-width="3"/>
  <path d="M64 58V64L68 67" stroke="#F6B93B" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
  <line x1="80" y1="53" x2="106" y2="53" stroke="#EFF0F1" stroke-width="4.5" stroke-linecap="round"/>
  <line x1="80" y1="64" x2="100" y2="64" stroke="#8C9BA5" stroke-width="3.5" stroke-linecap="round"/>
  <line x1="80" y1="75" x2="104" y2="75" stroke="#1ABC9C" stroke-width="4.5" stroke-linecap="round"/>
</svg>"""

ICONS_24: dict[str, str] = {
    # 1. Not balok dengan garis-garis lirik (Mode Lagu .LRC)
    "lyrics_mode": """<svg viewBox="0 0 24 24" fill="none" stroke="CURRENT_COLOR" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M9 18V5l10-2v13"/>
      <circle cx="6" cy="18" r="3"/>
      <circle cx="16" cy="16" r="3"/>
      <line x1="3" y1="9" x2="6" y2="9"/>
      <line x1="3" y1="13" x2="5" y2="13"/>
    </svg>""",
    # 2. Papan clapperboard film dengan garis subtitle (Mode Film .SRT/.ASS)
    "movie_mode": """<svg viewBox="0 0 24 24" fill="none" stroke="CURRENT_COLOR" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <rect x="3" y="4" width="18" height="16" rx="2"/>
      <line x1="3" y1="9" x2="21" y2="9"/>
      <line x1="8" y1="4" x2="6" y2="9"/>
      <line x1="14" y1="4" x2="12" y2="9"/>
      <line x1="7" y1="14" x2="17" y2="14"/>
      <line x1="9" y1="17" x2="15" y2="17"/>
    </svg>""",
    # 3. Gelombang audio dengan ikon stopwatch kecil (Sinkronisasi GPU per kata)
    "word_sync": """<svg viewBox="0 0 24 24" fill="none" stroke="CURRENT_COLOR" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M3 12v-2M7 15V7M11 18V4M15 11V8"/>
      <circle cx="17.5" cy="16.5" r="4.5"/>
      <path d="M17.5 14.5v2l1.2 1"/>
    </svg>""",
    # 4. Dua balon percakapan bertumpuk dengan simbol A dan 文 (Terjemahan bilingual)
    "bilingual": """<svg viewBox="0 0 24 24" fill="none" stroke="CURRENT_COLOR" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M4 5h10v7H8l-4 3V5z"/>
      <path d="M10 14h10v6l-3-2h-7v-4z"/>
      <path d="M7 9.5L8.5 7l1.5 2.5M7.5 9h2"/>
    </svg>""",
    # 5. Kunci pas / koreksi di atas gelombang suara (Auto-Repair Drift)
    "repair_drift": """<svg viewBox="0 0 24 24" fill="none" stroke="CURRENT_COLOR" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M3 16v-3M7 18v-7M11 16v-4"/>
      <path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.1-3.1a4 4 0 0 1-5.3 5.3L12 15l-2-2 3.5-3.5a4 4 0 0 1 5.3-5.3l-4.1 2.1z"/>
    </svg>""",
    # 6. Chip prosesor GPU dengan simbol petir (Akselerasi CUDA GPU)
    "gpu_cuda": """<svg viewBox="0 0 24 24" fill="none" stroke="CURRENT_COLOR" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <rect x="5" y="5" width="14" height="14" rx="2"/>
      <path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>
      <path d="M13 8l-3 4h4l-3 4"/>
    </svg>""",
    # 7. Perisai dengan panah putar balik (Manajer Backup & Pulihkan)
    "backup_shield": """<svg viewBox="0 0 24 24" fill="none" stroke="CURRENT_COLOR" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
      <path d="M9 11l-2 2 2 2"/>
      <path d="M7 13h5a3 3 0 1 0 0-6h-1"/>
    </svg>""",
    # 8. Folder dengan kaca pembesar (Pemindaian & filter direktori)
    "folder_scan": """<svg viewBox="0 0 24 24" fill="none" stroke="CURRENT_COLOR" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v3"/>
      <path d="M3 7v10a2 2 0 0 0 2 2h6"/>
      <circle cx="16.5" cy="16.5" r="3.5"/>
      <line x1="19" y1="19" x2="21.5" y2="21.5"/>
    </svg>""",
    # 9. Ikon mata di atas baris teks (Pratinjau langsung hasil LRC/SRT)
    "live_preview": """<svg viewBox="0 0 24 24" fill="none" stroke="CURRENT_COLOR" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M2 10s3.6-6 10-6 10 6 10 6-3.6 6-10 6-10-6-10-6z"/>
      <circle cx="12" cy="10" r="2.5"/>
      <line x1="5" y1="20" x2="19" y2="20"/>
    </svg>""",
    # 10. Tombol play di dalam lingkaran sinkronisasi (Uji kecocokan audio/video)
    "test_sync_play": """<svg viewBox="0 0 24 24" fill="none" stroke="CURRENT_COLOR" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M21 12a9 9 0 1 1-3-6.7"/>
      <polyline points="21 3 21 7 17 7"/>
      <polygon points="10 8.5 16 12 10 15.5 10 8.5"/>
    </svg>""",
    # 11. Tabung database dengan kilatan petir (Cache terjemahan lokal)
    "cache_db": """<svg viewBox="0 0 24 24" fill="none" stroke="CURRENT_COLOR" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <ellipse cx="11" cy="5" rx="7" ry="3"/>
      <path d="M4 5v6c0 1.66 3.13 3 7 3"/>
      <path d="M4 11v6c0 1.66 3.13 3 7 3"/>
      <path d="M18 11l-3 5h4l-3 5"/>
    </svg>""",
    # 12. Ikon penggeser / roda gigi (Pengaturan API & model Whisper)
    "settings_gear": """<svg viewBox="0 0 24 24" fill="none" stroke="CURRENT_COLOR" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <circle cx="12" cy="12" r="3"/>
      <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>
    </svg>""",
}


def get_app_icon(size: int = 64) -> QIcon:
    """Merender ikon aplikasi utama SyncLingo ke QIcon."""
    renderer = QSvgRenderer(QByteArray(APP_ICON_SVG.encode("utf-8")))
    pixmap = QPixmap(QSize(size, size))
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    return QIcon(pixmap)


def get_ui_icon(name: str, color: str = "#EFF0F1", size: int = 20) -> QIcon:
    """Merender salah satu dari 12 ikon antarmuka internal ke QIcon."""
    svg_template = ICONS_24.get(name, ICONS_24["settings_gear"])
    svg_colored = svg_template.replace("CURRENT_COLOR", color)
    renderer = QSvgRenderer(QByteArray(svg_colored.encode("utf-8")))
    pixmap = QPixmap(QSize(size, size))
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    return QIcon(pixmap)
