#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Deteksi interpreter Python: prioritaskan ~/02_kode/.venv/bin/python
if [[ -x "${HOME}/02_kode/.venv/bin/python" ]]; then
    PY_BIN="${HOME}/02_kode/.venv/bin/python"
elif [[ -x "${SCRIPT_DIR}/.venv/bin/python" ]]; then
    PY_BIN="${SCRIPT_DIR}/.venv/bin/python"
else
    PY_BIN="$(command -v python3)"
fi

echo "[INFO] Menggunakan Python: ${PY_BIN}"

if ! "${PY_BIN}" -m PyInstaller --version >/dev/null 2>&1; then
    echo "[ERROR] PyInstaller belum terpasang di ${PY_BIN}."
    echo "Pasang dengan: ${PY_BIN} -m pip install pyinstaller"
    exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "[PERINGATAN] ffmpeg tidak ditemukan di PATH. Pastikan ffmpeg & ffprobe terpasang saat runtime."
fi

rm -rf build dist/SyncLingo AppDir

echo "[INFO] Mem-build bundle --onedir ke dist/SyncLingo..."
"${PY_BIN}" -m PyInstaller \
    --noconfirm \
    --clean \
    --onedir \
    --windowed \
    --name SyncLingo \
    --collect-submodules core \
    --collect-submodules ui \
    --collect-submodules workers \
    --collect-submodules faster_whisper \
    --collect-submodules whisper \
    --collect-submodules stable_whisper \
    --collect-data faster_whisper \
    --collect-data whisper \
    --collect-data stable_whisper \
    --exclude-module pytest \
    --exclude-module tests \
    --exclude-module IPython \
    --exclude-module matplotlib \
    --exclude-module tkinter \
    main.py

echo "[INFO] Menyusun struktur AppDir..."
mkdir -p AppDir/usr/bin AppDir/usr/lib/synclingo AppDir/usr/share/applications AppDir/usr/share/icons/hicolor/scalable/apps

cp -a dist/SyncLingo/. AppDir/usr/lib/synclingo/
ln -sf ../lib/synclingo/SyncLingo AppDir/usr/bin/synclingo

cat > AppDir/AppRun << 'EOF'
#!/usr/bin/env bash
HERE="$(dirname "$(readlink -f "$0")")"
exec "${HERE}/usr/lib/synclingo/SyncLingo" "$@"
EOF
chmod +x AppDir/AppRun

if [[ -f packaging/synclingo.desktop ]]; then
    cp packaging/synclingo.desktop AppDir/synclingo.desktop
    cp packaging/synclingo.desktop AppDir/usr/share/applications/synclingo.desktop
fi

# Buat ikon SVG sederhana bila belum ada file ikon proyek
cat > AppDir/synclingo.svg << 'EOF'
<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">
  <rect width="128" height="128" rx="24" fill="#1F2933"/>
  <path d="M36 86V42l48-10v44" fill="none" stroke="#3DAEE9" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="30" cy="86" r="10" fill="#3DAEE9"/>
  <circle cx="78" cy="76" r="10" fill="#2ECC71"/>
</svg>
EOF
cp AppDir/synclingo.svg AppDir/usr/share/icons/hicolor/scalable/apps/synclingo.svg

if command -v appimagetool >/dev/null 2>&1; then
    echo "[INFO] Mengemas SyncLingo-x86_64.AppImage..."
    ARCH=x86_64 appimagetool AppDir dist/SyncLingo-x86_64.AppImage
    echo "[OK] AppImage selesai: dist/SyncLingo-x86_64.AppImage"
else
    echo "[OK] Bundle selesai di dist/SyncLingo dan struktur AppDir siap."
    echo "[INFO] appimagetool belum terpasang. Untuk mengemas AppImage:"
    echo "       Unduh appimagetool dari https://github.com/AppImage/AppImageKit/releases"
    echo "       lalu jalankan: ARCH=x86_64 appimagetool AppDir dist/SyncLingo-x86_64.AppImage"
fi
