@echo off
setlocal enabledelayedexpansion

set "INCLUDE_GPU=0"
if /I "%~1"=="--gpu" set "INCLUDE_GPU=1"
if /I "%SYNCLINGO_BUNDLE_GPU%"=="1" set "INCLUDE_GPU=1"

if defined PYTHON_BIN (
    set "PY_CMD=%PYTHON_BIN%"
) else (
    set "PY_CMD=python"
)

echo ========================================================
echo  SyncLingo Windows Build (PyInstaller --onedir --windowed)
if "%INCLUDE_GPU%"=="1" (
    echo  Mode: LENGKAP ^(dengan DLL NVIDIA/CUDA^)
) else (
    echo  Mode: RAMPING CPU/CORE ^(tanpa PyTorch/CUDA besar^)
)
echo ========================================================

"%PY_CMD%" -m PyInstaller --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] PyInstaller tidak ditemukan pada %PY_CMD%.
    echo Pasang dengan: %PY_CMD% -m pip install pyinstaller
    exit /b 1
)

where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [PERINGATAN] ffmpeg tidak ditemukan di PATH.
    echo SyncLingo tetap bisa dibuild, tetapi ffmpeg/ffprobe wajib ada saat runtime.
)

if exist build rmdir /s /q build
if exist dist\SyncLingo rmdir /s /q dist\SyncLingo

set "EXTRA_EXCLUDES=--exclude-module whisper --exclude-module stable_whisper --exclude-module torchvision --exclude-module torchaudio"
if "%INCLUDE_GPU%"=="0" (
    set "EXTRA_EXCLUDES=!EXTRA_EXCLUDES! --exclude-module torch --exclude-module nvidia --exclude-module triton --exclude-module sympy --exclude-module numba --exclude-module llvmlite"
)

"%PY_CMD%" -m PyInstaller ^
    --noconfirm ^
    --clean ^
    --onedir ^
    --windowed ^
    --name SyncLingo ^
    --collect-submodules core ^
    --collect-submodules ui ^
    --collect-submodules workers ^
    --collect-submodules faster_whisper ^
    --collect-data faster_whisper ^
    --exclude-module pytest ^
    --exclude-module tests ^
    --exclude-module IPython ^
    --exclude-module jupyter ^
    --exclude-module matplotlib ^
    --exclude-module scipy ^
    --exclude-module pandas ^
    --exclude-module tkinter ^
    --exclude-module PySide6.QtWebEngineCore ^
    --exclude-module PySide6.QtWebEngineWidgets ^
    --exclude-module PySide6.Qt3DCore ^
    --exclude-module PySide6.QtQuick ^
    --exclude-module PySide6.QtQml ^
    !EXTRA_EXCLUDES! ^
    main.py

if errorlevel 1 (
    echo [ERROR] Build PyInstaller gagal.
    exit /b 1
)

echo [INFO] Membersihkan artefak pengembangan pasca-build...
if exist "dist\SyncLingo\_internal\torch\include" rmdir /s /q "dist\SyncLingo\_internal\torch\include"
if exist "dist\SyncLingo\_internal\torch\share" rmdir /s /q "dist\SyncLingo\_internal\torch\share"
if exist "dist\SyncLingo\_internal" (
    del /s /q "dist\SyncLingo\_internal\*.a" "dist\SyncLingo\_internal\*.lib" "dist\SyncLingo\_internal\*.h" "dist\SyncLingo\_internal\*.hpp" "dist\SyncLingo\_internal\*.cmake" >nul 2>&1
)

echo.
echo [INFO] Laporan ukuran dist\SyncLingo:
powershell -NoProfile -Command "$sz = (Get-ChildItem -Recurse 'dist\SyncLingo' -File | Measure-Object -Property Length -Sum).Sum / 1MB; Write-Host ('Total: {0:N1} MB' -f $sz); Get-ChildItem -Recurse 'dist\SyncLingo' -File | Sort-Object Length -Descending | Select-Object -First 10 @{N='MB';E={[math]::Round($_.Length/1MB,1)}}, FullName | Format-Table -AutoSize"
echo [OK] Build selesai: dist\SyncLingo\SyncLingo.exe
echo [INFO] Bobot model Whisper tidak dibundel; diunduh otomatis saat runtime.
echo [INFO] Lanjutkan dengan: iscc installer_script.iss
endlocal
