@echo off
setlocal enabledelayedexpansion

echo ========================================================
echo  SyncLingo Windows Build (PyInstaller --onedir --windowed)
echo ========================================================

where pyinstaller >nul 2>&1
if errorlevel 1 (
    echo [ERROR] PyInstaller tidak ditemukan di PATH.
    echo Pasang dengan: pip install pyinstaller
    exit /b 1
)

where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [PERINGATAN] ffmpeg tidak ditemukan di PATH.
    echo SyncLingo tetap bisa dibuild, tetapi ffmpeg/ffprobe wajib ada saat runtime.
)

if exist build rmdir /s /q build
if exist dist\SyncLingo rmdir /s /q dist\SyncLingo

pyinstaller ^
    --noconfirm ^
    --clean ^
    --onedir ^
    --windowed ^
    --name SyncLingo ^
    --collect-submodules core ^
    --collect-submodules ui ^
    --collect-submodules workers ^
    --exclude-module pytest ^
    --exclude-module tests ^
    --exclude-module IPython ^
    --exclude-module matplotlib ^
    --exclude-module tkinter ^
    main.py

if errorlevel 1 (
    echo [ERROR] Build PyInstaller gagal.
    exit /b 1
)

echo.
echo [OK] Build selesai: dist\SyncLingo\SyncLingo.exe
echo [INFO] Bobot model Whisper tidak dibundel; diunduh otomatis saat runtime.
echo [INFO] Lanjutkan dengan: iscc installer_script.iss
endlocal
