#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

BUNDLE_ALL_BACKENDS="${SYNCLINGO_BUNDLE_ALL_BACKENDS:-0}"
for arg in "$@"; do
    case "$arg" in
        --all-backends)
            BUNDLE_ALL_BACKENDS=1
            ;;
        --slim)
            BUNDLE_ALL_BACKENDS=0
            ;;
        *)
            echo "[PERINGATAN] Argumen tidak dikenal diabaikan: ${arg}"
            ;;
    esac
done

# Deteksi interpreter Python: prioritaskan PYTHON_BIN, lalu ~/02_kode/.venv/bin/python, lalu .venv lokal
if [[ -n "${PYTHON_BIN:-}" ]]; then
    PY_BIN="${PYTHON_BIN}"
elif [[ -x "${HOME}/02_kode/.venv/bin/python" ]]; then
    PY_BIN="${HOME}/02_kode/.venv/bin/python"
elif [[ -x "${SCRIPT_DIR}/.venv/bin/python" ]]; then
    PY_BIN="${SCRIPT_DIR}/.venv/bin/python"
else
    PY_BIN="$(command -v python3)"
fi

echo "[INFO] Menggunakan Python: ${PY_BIN}"
echo "[INFO] Mode bundle backend: $( [[ "${BUNDLE_ALL_BACKENDS}" == "1" ]] && echo "SEMUA (faster_whisper + whisper + stable_whisper)" || echo "RAMPING (hanya faster_whisper)" )"

if ! "${PY_BIN}" -m PyInstaller --version >/dev/null 2>&1; then
    echo "[ERROR] PyInstaller belum terpasang di ${PY_BIN}."
    echo "Pasang dengan: ${PY_BIN} -m pip install pyinstaller"
    exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "[PERINGATAN] ffmpeg tidak ditemukan di PATH. Pastikan ffmpeg & ffprobe terpasang saat runtime."
fi

rm -rf build dist/SyncLingo AppDir

PYINSTALLER_ARGS=(
    --noconfirm
    --clean
    --onedir
    --windowed
    --name SyncLingo
    --collect-submodules core
    --collect-submodules ui
    --collect-submodules workers
    --collect-submodules faster_whisper
    --collect-data faster_whisper
    --exclude-module pytest
    --exclude-module tests
    --exclude-module IPython
    --exclude-module jupyter
    --exclude-module notebook
    --exclude-module matplotlib
    --exclude-module scipy
    --exclude-module pandas
    --exclude-module sklearn
    --exclude-module tkinter
    --exclude-module PySide6.QtWebEngineCore
    --exclude-module PySide6.QtWebEngineWidgets
    --exclude-module PySide6.Qt3DCore
    --exclude-module PySide6.Qt3DRender
    --exclude-module PySide6.QtQuick
    --exclude-module PySide6.QtQml
)

if [[ "${BUNDLE_ALL_BACKENDS}" == "1" ]]; then
    PYINSTALLER_ARGS+=(
        --collect-submodules whisper
        --collect-submodules stable_whisper
        --collect-data whisper
        --collect-data stable_whisper
    )
else
    # Jangan ikutkan PyTorch/CUDA & paket sistem besar pada mode ramping (hanya faster_whisper)
    PYINSTALLER_ARGS+=(
        --exclude-module whisper
        --exclude-module stable_whisper
        --exclude-module torch
        --exclude-module torch.distributions
        --exclude-module torchvision
        --exclude-module torchaudio
        --exclude-module nvidia
        --exclude-module triton
        --exclude-module sympy
        --exclude-module numba
        --exclude-module llvmlite
    )
fi

echo "[INFO] Mem-build bundle --onedir ke dist/SyncLingo..."
"${PY_BIN}" -m PyInstaller "${PYINSTALLER_ARGS[@]}" main.py

# Bersihkan artefak pengembangan yang tidak diperlukan saat runtime (mode --slim maupun --all-backends)
INTERNAL_DIR="dist/SyncLingo/_internal"
if [[ -d "${INTERNAL_DIR}" ]]; then
    echo "[INFO] Membersihkan artefak pengembangan di ${INTERNAL_DIR}..."
    rm -rf "${INTERNAL_DIR}/torch/include" "${INTERNAL_DIR}/torch/share"
    find "${INTERNAL_DIR}" -type f \( -name '*.a' -o -name '*.lib' -o -name '*.h' -o -name '*.hpp' -o -name '*.cmake' \) -delete 2>/dev/null || true

    CUDA_TOP="${INTERNAL_DIR}/libtorch_cuda.so"
    CUDA_SUB="${INTERNAL_DIR}/torch/lib/libtorch_cuda.so"
    if [[ -f "${CUDA_TOP}" && ! -L "${CUDA_TOP}" && -f "${CUDA_SUB}" ]]; then
        SZ_TOP="$(stat -c%s "${CUDA_TOP}")"
        SZ_SUB="$(stat -c%s "${CUDA_SUB}")"
        if [[ "${SZ_TOP}" == "${SZ_SUB}" ]]; then
            echo "[INFO] Deduplikasi libtorch_cuda.so -> symlink relatif torch/lib/libtorch_cuda.so"
            ln -sf "torch/lib/libtorch_cuda.so" "${CUDA_TOP}"
        fi
    fi
fi

if [[ -d dist/SyncLingo ]]; then
    echo ""
    echo "[INFO] Ringkasan ukuran bundle dist/SyncLingo:"
    du -sh dist/SyncLingo
    echo "[INFO] 10 subfolder/file terbesar di dist/SyncLingo:"
    du -ah dist/SyncLingo 2>/dev/null | sort -rh | head -n 10 || true
    echo ""
fi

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
    env -u SOURCE_DATE_EPOCH ARCH=x86_64 appimagetool AppDir dist/SyncLingo-x86_64.AppImage
    echo "[OK] AppImage selesai: dist/SyncLingo-x86_64.AppImage"
    du -sh dist/SyncLingo-x86_64.AppImage
else
    echo "[OK] Bundle selesai di dist/SyncLingo dan struktur AppDir siap."
    echo "[INFO] appimagetool belum terpasang. Untuk mengemas AppImage:"
    echo "       Unduh appimagetool dari https://github.com/AppImage/AppImageKit/releases"
    echo "       lalu jalankan: ARCH=x86_64 appimagetool AppDir dist/SyncLingo-x86_64.AppImage"
fi
