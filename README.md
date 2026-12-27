# SyncLingo

Aplikasi desktop **PySide6** untuk sinkronisasi, transkripsi AI, terjemahan bilingual/target-saja, dan perbaikan timestamp **Lirik Lagu (`.LRC`)** serta **Subtitle Film/Anime (`.SRT` / `.ASS`)**.

A lightweight **PySide6** desktop app for synchronizing, AI-transcribing, translating (bilingual or target-only), and repairing timestamps for **Song Lyrics (`.LRC`)** and **Movie/Anime Subtitles (`.SRT` / `.ASS`)**.

## Fitur Utama / Key Features
- **Live UI Switch (`ID | EN`)** — Bahasa antarmuka bisa diganti tanpa restart, terpisah dari bahasa target terjemahan.
- **Backend Hybrid (`faster-whisper` `int8_float16` + `stable-ts`)** — Cepat dan hemat VRAM (aman di GPU 4 GB), tanpa membundel bobot model di installer.
- **Deteksi Model Otomatis (`core/model_selector.py`)** — Menilai metadata MusicBrainz, genre, tempo, dan nama file.
- **Mode `Bilingual` vs `Hapus Bahasa Asli (Target Saja)`** — Saling eksklusif; mendukung penghapusan baris sumber lokal tanpa panggilan API pada file yang sudah bilingual, proteksi tag `.ass`/`.srt`, lewati event `{\p1}`, serta penanganan baris karaoke `{\k...}`.
- **Isolasi RAM Subprocess (`spawn`)** — Setiap grup model GPU berjalan di proses anak terpisah sehingga arena memori `ctranslate2`/`torch`/`numpy` langsung dikembalikan ke OS.
- **Auto-Backup & Circuit Breaker API** — Backup atomik sebelum menimpa file, serta fallback otomatis multi-provider (`bing_batch` → `bing` → `google_chrome` → `google_gtx` → `mymemory`).
- **UI Responsif & Seleksi Ala File Manager** — Toolbar 2 baris dengan popover `Opsi ▾`, orientasi `QSplitter` adaptif saat belah layar, sidebar collapsible, dan seleksi `Ctrl+A` / `Shift+Klik` / `Ctrl+Klik`.

## Prasyarat / Prerequisites
- **Python 3.11+**
- **FFmpeg & FFprobe** tersedia di `PATH`
- *(Opsional)* **GPU NVIDIA CUDA** (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12` untuk akselerasi `faster-whisper`)

## Menjalankan dari Source / Running from Source

### Linux (CachyOS / Arch — Fish / Bash)
```bash
~/02_kode/.venv/bin/python main.py
```

### Windows (PowerShell / CMD)
```bat
.venv\Scripts\python.exe main.py
```

## Menjalankan Pengujian / Running Tests
```bash
~/02_kode/.venv/bin/python -m compileall -q main.py core workers ui
~/02_kode/.venv/bin/python -m pytest -q
```

## Build Installer Lintas Platform / Packaging

### Windows (`build_exe.bat` + `installer_script.iss`)
1. Pastikan `pyinstaller` dan `ffmpeg` tersedia.
2. Jalankan `build_exe.bat` untuk menghasilkan `dist\SyncLingo\`.
3. Kompilasi `installer_script.iss` menggunakan **Inno Setup** (`iscc installer_script.iss`).

### Linux / CachyOS (`build_linux.sh` & Arch `PKGBUILD`)
```bash
chmod +x build_linux.sh
./build_linux.sh
```
Untuk paket native Arch / CachyOS:
```bash
cd packaging/arch
makepkg -si
```

> **Catatan / Note:** Bobot model Whisper (`*.bin`, `*.pt`, `*.safetensors`) **tidak** dibundel ke dalam installer agar ukuran distribusi tetap kecil; model diunduh otomatis saat pertama kali dipakai.
