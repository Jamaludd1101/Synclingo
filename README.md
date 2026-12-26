# SyncLingo

Aplikasi desktop **PySide6** untuk sinkronisasi, transkripsi AI, terjemahan bilingual/target-saja, dan perbaikan timestamp **Lirik Lagu (`.LRC`)** serta **Subtitle Film/Anime (`.SRT` / `.ASS`)**.

A lightweight **PySide6** desktop app for synchronizing, AI-transcribing, translating (bilingual or target-only), and repairing timestamps for **Song Lyrics (`.LRC`)** and **Movie/Anime Subtitles (`.SRT` / `.ASS`)**.

## Fitur Utama / Key Features
<<<<<<< HEAD

- **Live UI Switch (`ID | EN`)** — Bahasa antarmuka bisa diganti tanpa restart, terpisah dari bahasa target terjemahan.
- **Profil Output Universal & Karaoke (`core/lrc_engine.py`, `core/srt_engine.py`)**:
  - **LRC Kompatibel Universal** — Presisi 2 digit sentidetik (`.xx`), `UTF-8` tanpa BOM, line ending seragam, dan *offset baking* otomatis (`[offset:0]`) agar waktu tetap konsisten di pemutar yang mengabaikan tag offset.
  - **Enhanced LRC Karaoke** — Timestamp kata `<mm:ss.xx>` monoton naik dengan tag penutup akhir baris nonaktif secara default agar aman di lebih banyak pemutar.
  - **SRT Video Standar** — Format `HH:MM:SS,mmm --> HH:MM:SS,mmm` dengan pemisah desimal koma.
  - **ASS Karaoke Video** — Format `H:MM:SS.cc` dengan durasi sentidetik `{\kf...}` yang tepat sama dengan selisih `End - Start`.
- **Backend Hybrid & Fallback Build Ramping (`faster-whisper` `int8_float16` + `stable-ts`)** — Hemat VRAM (aman di GPU 4 GB), *stage-based batching*, dan fallback pembagian batch otomatis saat CUDA OOM. Pada build ramping (`--slim` tanpa `torch` / `stable-ts`), fitur `Repair Drift`, `Force Re-align`, dan penyelarasan per kata otomatis beralih ke `faster-whisper` (`word_timestamps=True`).
- **Deteksi Model & Validasi Disk Konsisten (`core/model_selector.py`, `core/library_index.py`)** — Menilai metadata tertanam, genre, kepadatan `kar/dtk` aktual dari disk, pengulangan baris halusinasi, serta menyimpan override manual per file (`forced_language` & lirik manual) memakai kunci ukuran + durasi + *partial hash*.
- **Mode `Bilingual` vs `Hapus Bahasa Asli (Target Saja)`** — Saling eksklusif; mendukung penghapusan baris sumber lokal pada file yang sudah bilingual, proteksi tag `.ass`/`.srt`, serta pengikatan ID baris agar pasangan timestamp tidak bergeser.
- **Isolasi RAM Subprocess (`spawn`)** — Setiap grup model GPU berjalan di proses anak terpisah sehingga memori `ctranslate2`/`torch`/`numpy` langsung dikembalikan ke OS.
- **Auto-Backup & Circuit Breaker API** — Penulisan atomik (`.tmp` → replace) dengan backup otomatis sebelum menimpa file, serta fallback multi-provider (`bing_batch` → `bing` → `google_chrome` → `google_gtx` → `mymemory`).
- **UI Responsif & Seleksi Ala File Manager** — Toolbar 2 baris dengan popover `Opsi ▾`, pratinjau + diff sebelum/sesudah, orientasi `QSplitter` adaptif saat belah layar, dan seleksi `Ctrl+A` / `Shift+Klik` / `Ctrl+Klik`.

## Panduan Settingan Terbaik untuk Setiap Kondisi
=======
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
>>>>>>> 9ca98d4 (perbaikan bug 2.0.2)

## Menjalankan dari Source / Running from Source

<<<<<<< HEAD
| Kondisi File / Tujuan | Preset & Model | Profil Output | Opsi Aktif (Centang) | Opsi Dimatikan & Tombol Aksi |
| :--- | :--- | :--- | :--- | :--- |
| **Lagu normal (diputar di banyak pemutar / HP)** | `Otomatis` / `Musik Normal` (`small`) | **LRC Kompatibel Universal** (`.xx`, per baris) | `Auto-Backup` (tambah `Terjemahan Bilingual` bila perlu) | Matikan `Paksa Generate Ulang`, `Force Re-align`, dan `Hapus Bahasa Asli`; klik **Mulai Proses Massal** |
| **Lagu karaoke per kata (AIMP, MusicBee, Fooyin)** | `Musik Normal` (`small`) | **Enhanced LRC Karaoke** (`<mm:ss.xx>`, `.xx`) | `Auto-Backup`, `Karaoke Per-Kata (GPU)` | Biarkan tag penutup kosong `<...>` di akhir baris mati; klik **Mulai Proses Massal** |
| **Rap cepat, phonk, remix, atau slowed/reverb** | `Phonk / Slowed (Anti-Halusinasi)` (`large-v3-turbo`) | **LRC Kompatibel Universal** atau **Enhanced LRC Karaoke** | `Auto-Backup`, VAD longgar | Jika bahasa salah terdeteksi (mis. lagu Inggris terbaca `RU`/`AUTO`), atur **Paksa Bahasa Audio** lewat ikon roda gigi di baris itu |
| **Folder sudah punya `.lrc`/`.srt` dan hanya ingin sapuan aman** | `Otomatis (Tag / Nama File)` | Sesuai pemutar tujuan | `Auto-Backup` (opsional `Terjemahan Bilingual` / `Karaoke Per-Kata`) | **Jangan** mencentang semua opsi sekaligus; matikan `Paksa Generate Ulang`, `Force Re-align`, dan `Hapus Bahasa Asli` |
| **Hanya ingin mengecek apakah lirik benar milik lagu itu** | `Otomatis (Tag / Nama File)` | Tidak mengubah file | `Auto-Backup` saja | Matikan seluruh opsi pengubah teks; cek header `[ti:]`/`[ar:]`/`[length:]` di panel **Pratinjau**, lalu klik **Putar Pratinjau (5 dtk)** |
| **Teks lirik benar, tetapi waktu geser jauh (`> 2,5` dtk) atau menumpuk** | `Otomatis` (atau `Phonk / Slowed` untuk beat padat) | Sesuai pemutar tujuan | `Auto-Backup`, `Karaoke Per-Kata (GPU)` | Matikan `Paksa Generate Ulang`; centang baris terkait lalu klik **Repair Drift** |
| **Teks lirik benar, tetapi waktu geser tipis (`< 2,5` dtk)** | `Otomatis` (atau `Phonk / Slowed` untuk beat padat) | Sesuai pemutar tujuan | `Auto-Backup`, `Karaoke Per-Kata (GPU)`, `Force Re-align` | Matikan `Paksa Generate Ulang`; centang baris terkait lalu klik **Mulai Proses** (teks asli tetap dipertahankan) |
| **Baris berstatus `Perlu Cek / Halusinasi`** | `Otomatis` / `Phonk / Slowed` (`large-v3-turbo`) | Sesuai pemutar tujuan | `Auto-Backup` (tambah `Cari Lirik Online (LRCLIB)` bila teks ngawur) | Jika teksnya masih benar (cuma *reff* berulang), pakai `Force Re-align`; jika benar-benar halusinasi atau salah lagu, klik **Generate Ulang** khusus baris itu |
| **Film / serial Barat atau Anime (subtitle standar)** | `Film Inggris / Barat` atau `Anime / Film JP` (`large-v3-turbo`) | **SRT Video Standar** (`HH:MM:SS,mmm`, koma) | `Auto-Backup`, `Ekstrak Softsub` | Pilih **Trek Audio** sesuai bahasa asli dialog sebelum transkripsi GPU |
| **Video lirik / karaoke dengan sapuan warna** | Sesuai tempo (`small` / `turbo`) | **ASS Karaoke Video** (`H:MM:SS.cc` + `{\kf...}`) | `Auto-Backup`, `Karaoke Per-Kata (GPU)` | Untuk TV atau pemutar ringan yang mengabaikan efek ASS, lakukan *burn-in* (hardsub) lewat FFmpeg |
| **Hanya ingin teks terjemahan tanpa baris bahasa asli** | Sesuai jenis media | LRC Universal / SRT | `Auto-Backup`, `Hapus Bahasa Asli (Target Saja)` | Matikan `Terjemahan Bilingual` (keduanya saling menggantikan) |

### Aturan Penting Saat Memilih Opsi

- **Jangan mencentang semua kotak di `Opsi ▾` sekaligus:** `Terjemahan Bilingual` dan `Hapus Bahasa Asli (Target Saja)` saling berlawanan, sedangkan `Paksa Generate Ulang` akan mengabaikan file `.lrc`/`.srt` lama yang sebenarnya sudah rapi dan mentranskripsi ulang dari nol.
- **Alur paling cepat untuk koleksi besar:** Proses dulu baris normal dengan setelan aman, lalu buka chip filter **`Perlu Cek / Halusinasi`** untuk menangani baris bermasalah satu per satu menggunakan **Repair Drift**, **Force Re-align**, **Pilih/Cari Ulang Lirik Manual**, atau **Generate Ulang**.
- **Override per lagu tersimpan permanen:** Pengaturan **Paksa Bahasa Audio** dan pilihan lirik manual diikat ke identitas file (ukuran + durasi + *partial hash*), sehingga tetap dipakai saat aplikasi ditutup lalu dibuka kembali.

## Prasyarat / Prerequisites

- **Python 3.11+**
- **FFmpeg & FFprobe** tersedia di `PATH`
- *(Opsional)* **GPU NVIDIA CUDA** untuk akselerasi inferensi GPU

## Menjalankan dari Source / Running from Source

### Linux (CachyOS / Arch — Fish / Bash)

=======
### Linux (CachyOS / Arch — Fish / Bash)
>>>>>>> 9ca98d4 (perbaikan bug 2.0.2)
```bash
~/02_kode/.venv/bin/python main.py
```

### Windows (PowerShell / CMD)
<<<<<<< HEAD

=======
>>>>>>> 9ca98d4 (perbaikan bug 2.0.2)
```bat
.venv\Scripts\python.exe main.py
```

## Menjalankan Pengujian / Running Tests
<<<<<<< HEAD

```bash
env PYTHONPATH=.. ~/02_kode/.venv/bin/python -m compileall -q main.py core workers ui
env PYTHONPATH=.. ~/02_kode/.venv/bin/python -m pytest -q tests
```

## Build Installer Lintas Platform / Packaging

### Windows (`build_exe.bat` + `installer_script.iss`)

1. Pastikan `pyinstaller` dan `ffmpeg` tersedia (bisa menentukan interpreter lewat `PYTHON_BIN`).
2. Jalankan `build_exe.bat` untuk build ramping CPU/core (`faster_whisper` saja), atau `build_exe.bat --gpu` untuk menyertakan DLL NVIDIA/CUDA.
3. Kompilasi `installer_script.iss` menggunakan **Inno Setup** (`iscc installer_script.iss`, kompresi `lzma2/ultra64` + `SolidCompression=yes`).

### Linux / CachyOS (`build_linux.sh` & Arch `PKGBUILD`)

```bash
chmod +x build_linux.sh
# Mode ramping (default: hanya faster_whisper, AppImage ~232 MB)
./build_linux.sh --slim

# Mode lengkap (menyertakan backend tambahan whisper & stable_whisper)
./build_linux.sh --all-backends
```

Untuk paket native Arch / CachyOS:

```bash
cd packaging/arch
makepkg -fsi
```

> **Catatan / Note:** Bobot model Whisper diunduh otomatis saat pertama kali dipakai ke direktori cache pengguna agar ukuran installer tetap kecil. Hanya folder cache model (`models\*`, `cache\*`, `huggingface\*`) yang dikecualikan di Inno Setup sehingga aset internal runtime seperti model VAD Silero (`.onnx`) tetap utuh.
=======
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
>>>>>>> 9ca98d4 (perbaikan bug 2.0.2)
