"""
Sistem internasionalisasi (i18n) ringan berbasis kamus Python untuk SyncLingo.
Mendukung pergantian bahasa antarmuka langsung (ID <-> EN) tanpa file .qm eksternal
dan menyimpan preferensi terakhir pengguna secara persisten di ~/.config/synclingo/ui_config.json.
"""

import json
import os
from typing import Callable, Dict, List

CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".config", "synclingo")
UI_CONFIG_PATH = os.path.join(CONFIG_DIR, "ui_config.json")

SUPPORTED_LANGUAGES = ("id", "en")

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "id": {
        # Umum & Header
        "app_title": "SyncLingo — AI Bilingual & Word Sync",
        "app_subtitle": "AI Bilingual & Word Sync",
        "mode_header": "MODE PEMROSESAN",
        "util_header": "UTILITAS & PENYIMPANAN",
        "mode_lyrics": "  Lirik Lagu (.LRC)",
        "mode_lyrics_tip": "Beralih ke mode lirik lagu (.lrc) untuk terjemahan bilingual, karaoke per-kata, repair drift, dan auto-generate dari audio.",
        "mode_movie": "  Subtitle Film (.SRT / .ASS)",
        "mode_movie_tip": "Beralih ke mode subtitle film (.srt/.ass) dengan pencarian rekursif, softsub, pemilih trek audio, dan Whisper large-v3-turbo.",
        "btn_backup_mgr": "  Manajer Backup",
        "btn_backup_mgr_tip": "Melihat daftar file cadangan asli (.lrc_backup / .srt_backup) dan memulihkannya kapan saja.",
        "btn_cache_mgr": "  Cache Terjemahan",
        "btn_cache_mgr_tip": "Mengelola cache terjemahan lokal JSON untuk mempercepat proses dan menghemat kuota API.",
        "btn_settings": "  Pengaturan (GPU & API)",
        "btn_settings_tip": "Mengatur target eksekusi CUDA/CPU, batas toleransi anti-geser, prioritas provider, dan status Circuit Breaker.",
        "gpu_ready": "GPU CUDA Siap",
        "gpu_cpu": "Mode CPU",
        "gpu_tip": "Deteksi cepat hardware GPU via nvidia-smi. PyTorch & Whisper hanya dimuat saat proses berjalan dan dibersihkan setelah selesai.",
        "whisper_label": "Whisper:",
        "whisper_tip": "Model default untuk mode ini. Untuk mode Lirik, tiap baris otomatis dipilih oleh model_selector (small / large-v3-turbo).",
        "ui_lang_tip": "Ganti bahasa antarmuka aplikasi (Indonesia / Inggris) tanpa memengaruhi bahasa target terjemahan lirik/subtitle.",
        "guide_btn_tip": "Buka panduan perbandingan kapan memakai Repair Drift, Force Re-align, dan Paksa Generate Ulang.",
        # Toolbar
        "folder_placeholder": "Direktori koleksi musik atau video...",
        "folder_tip": "Lokasi folder utama yang dipindai secara rekursif. Tekan Enter untuk memindai ulang.",
        "btn_browse": " Pilih Folder",
        "btn_browse_tip": "Membuka dialog untuk memilih folder koleksi musik atau film.",
        "btn_sub_folder": " Folder Subtitle Terpisah",
        "btn_sub_folder_active": " Sub: {name}",
        "btn_sub_folder_tip": "Opsional: pilih direktori terpisah berisi file .srt/.ass apabila tidak disimpan di folder yang sama dengan video.",
        "btn_sub_folder_clear_tip": "Hapus pilihan folder subtitle terpisah.",
        "filter_placeholder": "Cari judul, artis, film, atau alasan...",
        "filter_tip": "Menyaring in-memory index secara instan tanpa membaca ulang file dari disk.",
        "btn_start_batch": " Mulai Proses Massal",
        "btn_start_batch_tip": "Memproses semua item yang dicentang (terjemahan bilingual, sinkronisasi, atau auto-generate untuk media tanpa teks).",
        "btn_regenerate": " Generate Ulang",
        "btn_regenerate_tip": "Langsung mengabaikan teks lama untuk file yang sedang dipilih/dicentang, menjalankan Auto-Backup, lalu generate ulang dari audio/video asli.",
        "btn_repair_drift": " Repair Drift",
        "btn_repair_drift_tip": "Khusus .lrc: memperbaiki timestamp yang menumpuk atau bergeser melebihi batas toleransi (default 2.5 detik).",
        "btn_extract_softsub": " Ekstrak Softsub",
        "btn_extract_softsub_tip": "Mengekstrak stream subtitle internal (.srt/.ass) dari video terpilih via FFmpeg tanpa transkripsi GPU.",
        "btn_safe_stop": "Hentikan Aman",
        "btn_safe_stop_tip": "Menghentikan antrean secara aman setelah file/chunk yang sedang diproses selesai ditulis dan membersihkan VRAM.",
        # Baris Konfigurasi
        "tgl_bilingual": "Terjemahan Bilingual",
        "tgl_bilingual_tip": "Menambahkan baris terjemahan tepat di bawah teks asli tanpa menghapus teks aslinya.",
        "src_auto": "Sumber: Auto",
        "src_en": "Inggris (en)",
        "src_ja": "Jepang (ja)",
        "src_ko": "Korea (ko)",
        "src_zh": "Mandarin (zh)",
        "src_id": "Indonesia (id)",
        "src_tip": "Bahasa teks/audio asli. Gunakan Auto agar dideteksi otomatis.",
        "tgt_id": "Target: ID",
        "tgt_en": "Target: EN",
        "tgt_ja": "Target: JA",
        "tgt_tip": "Bahasa tujuan terjemahan lirik/subtitle (terpisah dari bahasa UI).",
        "api_auto": "API: Auto (Circuit Breaker)",
        "api_tip": "Pilih provider terjemahan utama. Mode Auto memakai Circuit Breaker otomatis jika ada API terkena limit.",
        "tgl_karaoke": "Karaoke Per-Kata (GPU)",
        "tgl_karaoke_tip": "Menyelaraskan timestamp tiap kata (<mm:ss.xx>) menggunakan forced alignment GPU.",
        "tempo_tip": "Estimasi rata-rata kecepatan vokal dari file .lrc pada index saat ini.",
        "tgl_force_realign": "Force Re-align",
        "tgl_force_realign_tip": "Memaksa penyelarasan ulang timestamp meskipun file sudah berstatus GPU Aligned atau Optimal.",
        "tgl_online_lyrics": "Cari Lirik Online (LRCLIB)",
        "tgl_online_lyrics_tip": "Saat file lagu belum punya .lrc, coba cari dulu di arsip online LRCLIB sebelum memakai Whisper.",
        "tgl_online_subtitles": "Cari Subtitle Online (OpenSubtitles Gratis)",
        "tgl_online_subtitles_tip": "Saat video belum punya .srt/.ass, coba cari di OpenSubtitles (API key gratis opsional) sebelum memakai Whisper.",
        "settings_os_key_label": "OpenSubtitles API Key:",
        "settings_os_key_placeholder": "Opsional — tempel API key gratis OpenSubtitles",
        "settings_os_key_tip": "Opsional untuk fitur Cari Subtitle Online di mode Film/Anime. Buat akun gratis di opensubtitles.com untuk mendapatkan API key pribadi (disimpan lokal).",
        "tgl_online_subtitles_need_key": "Cari Subtitle Online (perlu API key)",
        "dlg_os_key_title": "OpenSubtitles API Key Belum Diisi",
        "dlg_os_key_body": "Untuk mencari subtitle film/anime online gratis di OpenSubtitles, isi API key pribadi kamu di Pengaturan.\n\nJika dilewati sekarang, SyncLingo tetap berjalan normal secara offline (ekstrak subtitle internal -> Whisper).",
        "dlg_os_key_open_settings": "Buka Pengaturan",
        "dlg_os_key_later": "Nanti saja",
        "settings_os_key_status_empty": "Status: Belum diisi — pencarian online dilewati (tetap offline).",
        "settings_os_key_status_saved": "Status: Tersimpan lokal di konfigurasi SyncLingo.",
        "settings_os_key_status_env": "Status: Aktif dari environment variable OPENSUBTITLES_API_KEY.",
        "settings_os_key_link": "Daftar API key gratis di <a href='https://www.opensubtitles.com/en/consumers'>opensubtitles.com</a>",
        "tgl_extract_sub": "Ekstrak Softsub",
        "tgl_extract_sub_tip": "Otomatis mengekstrak trek subtitle teks internal (.mkv/.mp4) sebelum menerjemahkan.",
        "lbl_max_chars": "Maks. Kar/Baris:",
        "spin_max_chars_tip": "Batas karakter maksimum per baris subtitle (default 42, maks. 2 baris).",
        "lbl_audio_track": "Trek Audio:",
        "combo_audio_track_tip": "Pilih trek audio film yang akan ditranskripsi oleh Whisper (dideteksi otomatis via ffprobe).",
        "tgl_auto_backup": "Auto-Backup",
        "tgl_auto_backup_tip": "Menyimpan salinan asli file sebelum pertama kali diubah atau di-generate ulang.",
        "tgl_force_regen": "Paksa Generate Ulang",
        "tgl_force_regen_tip": "Opsi saat menekan Mulai Proses Massal: backup lalu generate ulang seluruh item terpilih dari audio/video asli.",
        # Contextual Hint
        "hint_default_lyrics": "Tip: Sorot salah satu toggle di atas untuk melihat fungsinya. File 'Siap Generate' otomatis ditranskripsi saat Mulai Proses Massal.",
        "hint_default_movie": "Tip: Mode film otomatis memakai large-v3-turbo (int8_float16) + VAD dan pemrosesan per chunk 12 menit untuk video panjang.",
        "hint_bilingual": "Terjemahan Bilingual: menambah baris terjemahan di bawah teks asli via API multi-provider & Circuit Breaker.",
        "hint_karaoke": "Karaoke Per-Kata: menyelaraskan timestamp tiap kata <mm:ss.xx> dari audio asli (memprioritaskan lirik tertanam jika ada).",
        "hint_force_realign": "Force Re-align: menyelaraskan ulang timestamp file yang sudah optimal (teks lirik tetap dipertahankan).",
        "hint_force_regen": "Paksa Generate Ulang: hanya berlaku saat menekan 'Mulai Proses Massal' — mengabaikan teks lama, backup dulu, lalu transkripsi dari nol.",
        "hint_auto_backup": "Auto-Backup: salinan asli selalu disimpan ke .lrc_backup / .srt_backup sebelum file ditimpa.",
        "hint_extract_sub": "Ekstrak Softsub: gunakan stream subtitle internal .mkv/.mp4 via FFmpeg — jauh lebih cepat dari transkripsi GPU.",
        # Chip Filter & Tabel
        "select_all": "Pilih Semua",
        "select_all_tip": "Mencentang atau membatalkan centang seluruh item yang sedang tampil di tabel.",
        "chip_all": "Semua ({n})",
        "chip_ready": "Siap Generate ({n})",
        "chip_check": "Perlu Cek / Halusinasi ({n})",
        "chip_clean": "Sudah Rapi ({n})",
        "chip_all_tip": "Tampilkan seluruh file pada index folder saat ini.",
        "chip_ready_tip": "Tampilkan media audio/video yang belum memiliki file lirik/subtitle.",
        "chip_check_tip": "Tampilkan file yang terdeteksi drift, gagal, atau potensi halusinasi pengulangan kata.",
        "chip_clean_tip": "Tampilkan file yang sudah Optimal atau GPU Aligned tanpa masalah kualitas.",
        "queue_summary": "{shown} / {total} file ditampilkan",
        "col_select": "Pilih",
        "col_name": "Nama File",
        "col_media": "Media Pendamping",
        "col_model": "Model AI",
        "col_lang_tempo": "Bahasa & Tempo",
        "col_status": "Status",
        "col_actions": "Aksi",
        "col_select_tip": "Centang baris yang ingin ikut diproses.",
        "col_name_tip": "Nama file lirik (.lrc), subtitle (.srt/.ass), atau media audio/video.",
        "col_media_tip": "Status pasangan audio/video atau jumlah trek softsub/audio internal.",
        "col_model_tip": "Model Whisper otomatis dari model_selector.py (klik badge untuk override manual per baris).",
        "col_lang_tempo_tip": "Bahasa terdeteksi beserta kecepatan vokal (kar/dtk) atau jumlah dialog.",
        "col_status_tip": "Badge status ringkas. Arahkan kursor ke badge untuk melihat alasan detail.",
        "col_actions_tip": "Pratinjau/Diff, Pulihkan Backup, atau Generate Ulang file ini.",
        "model_badge_tip": "Keputusan otomatis: {reason}\nKlik untuk override manual (Auto / small / large-v3-turbo).",
        "model_override_tip": "Override manual: {model}\nKlik untuk mengubah kembali ke Auto atau model lain.",
        # Status Badge
        "status_ready_generate": "Siap Generate",
        "status_ready_generate_tip": "Belum ada file teks (.lrc/.srt/.ass). Siap ditranskripsi otomatis oleh Whisper.",
        "status_optimal": "Optimal",
        "status_gpu_aligned": "GPU Aligned",
        "status_need_repair": "Perlu Repair",
        "status_hallucination": "Perlu Cek",
        "status_processing": "Memproses...",
        "status_ready_extract": "Siap Ekstrak",
        "status_unprocessed": "Belum Diproses",
        "status_skipped": "Dilewati",
        "status_no_subtitle": "Tanpa Subtitle",
        "status_generated": "Generated",
        "status_regenerated": "Di-generate Ulang",
        "status_failed": "Gagal",
        # Menu Konteks & Aksi Baris
        "ctx_preview": "Pratinjau Teks",
        "ctx_diff": "Bandingkan Diff",
        "ctx_regen": "Generate Ulang (Teks Ngawur)",
        "ctx_extract": "Ekstrak Softsub Internal",
        "ctx_restore": "Pulihkan dari Backup",
        "ctx_open_dir": "Buka Folder File",
        "act_prev_tip": "Buka isi teks di panel Pratinjau.",
        "act_restore_tip": "Pulihkan file ke versi asli dari folder backup.",
        "act_regen_tip": "Generate Ulang file ini dari audio/video asli (backup otomatis terlebih dahulu).",
        # Pratinjau & Diff
        "preview_title": "Pratinjau Hasil Langsung",
        "tab_preview": "Pratinjau",
        "tab_diff": "Diff (Sebelum ↔ Sesudah)",
        "btn_test_play": " Putar Pratinjau (5 dtk)",
        "btn_test_stop": " Hentikan Pratinjau",
        "btn_test_play_tip": "Memutar cuplikan audio/video 5 detik dari baris lirik/dialog pertama untuk menguji sinkronisasi.",
        "preview_empty": "Pilih salah satu baris pada tabel di sebelah kiri untuk melihat isi LRC / SRT / ASS...",
        "preview_missing": "File teks belum tersedia (status: Siap Generate).\nJalankan 'Mulai Proses Massal' atau 'Generate Ulang' untuk membuat teks via Whisper.",
        "diff_no_backup": "Belum ada file backup untuk dibandingkan.\nPerbandingan 'Sebelum vs Sesudah' otomatis tampil setelah file pernah diubah atau di-generate ulang.",
        "diff_identical": "File saat ini identik dengan versi cadangan asli.",
        "diff_header": "Menampilkan perbedaan: Backup Asli (merah) ↔ File Saat Ini (hijau)\n",
        # Log Konsol
        "console_title": "Log Konsol Proses (Real-Time)",
        "btn_clear_log": "Bersihkan",
        "btn_clear_log_tip": "Menghapus seluruh baris riwayat pada konsol log.",
        "log_startup": "[INFO] SyncLingo siap digunakan (cold-start cepat tanpa memuat PyTorch).",
        "log_lang_switched": "[UI] Bahasa antarmuka diubah ke: Bahasa Indonesia.",
        "log_index_loaded": "[INDEX] {count} file dimuat ke in-memory index ({elapsed:.0f} ms).",
        "log_rescan_done": "[SELESAI] Pemindaian ulang selesai.",
        # Dialog Panduan Mode
        "guide_title": "Panduan Mode & Perbandingan Fitur",
        "guide_intro": "Pilih aksi yang tepat sesuai kondisi file lirik atau subtitle Anda:",
        "guide_col_action": "Aksi / Opsi",
        "guide_col_when": "Kapan Digunakan",
        "guide_col_effect": "Dampak pada File",
        "guide_repair_name": "Repair Drift",
        "guide_repair_when": "Lirik sudah benar tetapi timestamp menumpuk atau melenceng > 2.5 detik.",
        "guide_repair_effect": "Menyelaraskan ulang baris bermasalah saja menggunakan jangkar backup asli.",
        "guide_realign_name": "Force Re-align",
        "guide_realign_when": "Teks lirik sudah akurat tetapi ingin memperbarui karaoke per-kata <mm:ss.xx>.",
        "guide_realign_effect": "Memproses ulang file yang sudah Optimal/GPU Aligned tanpa menghapus teks lirik.",
        "guide_regen_name": "Paksa Generate Ulang",
        "guide_regen_when": "Teks lama ngawur, tidak lengkap, bahasa salah, atau terkena halusinasi berulang.",
        "guide_regen_effect": "Backup file lama terlebih dahulu, lalu transkripsi ulang total dari audio/video asli.",
        "guide_note_models": "<b>Pemilihan Model Otomatis (RTX 3050 4 GB):</b><br>• <b>small (int8_float16):</b> vokal normal, instrumental/phonk (+ VAD ketat).<br>• <b>large-v3-turbo (int8_float16):</b> rap/metal, slowed/reverb/remix, kepadatan ≥ 19 kar/dtk, serta seluruh Mode Film.",
        "btn_close": "Tutup",
        # Dialog Ringkasan Batch
        "summary_title": "Ringkasan Selesai Proses Massal",
        "summary_header": "Proses antrean selesai. VRAM & RAM model AI telah dibersihkan.",
        "kpi_total": "Total Diproses",
        "kpi_success": "Berhasil",
        "kpi_regen": "Di-generate",
        "kpi_skipped": "Dilewati",
        "kpi_failed": "Gagal",
        "kpi_time": "Total Waktu",
        "summary_err_label": "Rincian File Gagal:",
        "summary_err_col_file": "Nama File",
        "summary_err_col_reason": "Alasan Singkat",
        "btn_reselect_failed": "Pilih Ulang yang Gagal",
        "btn_reselect_failed_tip": "Tutup dialog dan centang otomatis hanya file yang gagal agar mudah dicoba ulang.",
        "btn_export_log": "Ekspor Log Gagal",
        "btn_export_log_tip": "Simpan daftar file gagal beserta alasannya ke file .txt.",
        "btn_close_summary": "Tutup Ringkasan",
        # Dialog Konfirmasi & Peringatan
        "msg_proc_running_title": "Proses Sedang Berjalan",
        "msg_proc_running_body": "Hentikan proses massal terlebih dahulu sebelum mengganti mode.",
        "msg_empty_queue_title": "Antrean Kosong",
        "msg_empty_queue_repair": "Tidak ada file berstatus 'Perlu Repair' yang dicentang.",
        "msg_empty_queue_all": "Pilih minimal satu file pada tabel antrean.",
        "msg_confirm_regen_title": "Konfirmasi Generate Ulang",
        "msg_confirm_regen_single": "Generate ulang teks untuk:\n{name}\n\nFile lama akan di-backup terlebih dahulu (jika Auto-Backup aktif), lalu transkripsi dibuat dari nol.",
        "msg_confirm_regen_batch": "Generate ulang {count} item terpilih dari audio/video asli menggunakan Whisper?\n\nFile .lrc / .srt / .ass yang sudah ada akan di-backup terlebih dahulu sebelum ditimpa.",
        "msg_no_media_title": "Audio/Video Tidak Ditemukan",
        "msg_no_media_body": "Tidak ada file audio/video pendamping yang cocok untuk transkripsi ulang.",
        "msg_no_softsub_title": "Softsub Tidak Tersedia",
        "msg_no_softsub_body": "Video ini tidak memiliki stream subtitle teks internal (.srt/.ass). Gunakan Generate Ulang dengan Whisper.",
        "msg_close_confirm": "Proses massal masih aktif. Hentikan aman, selesaikan file saat ini, lalu tutup aplikasi?",
        "msg_backup_missing_title": "Backup Tidak Ditemukan",
        "msg_backup_missing_body": "File cadangan tidak tersedia untuk item ini.",
        "export_saved_title": "Log Diekspor",
        "export_saved_body": "Log kegagalan berhasil disimpan ke:\n{path}",
        "audio_track_auto": "Otomatis (Trek 0)",
        "audio_track_item": "Track {idx}: {lang}{title}",
        "status_instrumental": "Instrumental",
        "btn_open_player": " Buka di Player",
        "btn_open_player_tip": "Membuka file media/subtitle di pemutar pilihan Anda (diatur di Pengaturan).",
        "btn_save_edit": " Simpan Edit",
        "btn_save_edit_tip": "Menyimpan perubahan manual pada tab Pratinjau secara atomik (Auto-Backup aktif).",
        "preset_label": "Preset:",
        "preset_tip": "Terapkan kombinasi pengaturan sekali klik sesuai jenis konten.",
        "preset_auto": "Otomatis (Tag / Nama File)",
        "preset_movie_en": "Film Inggris / Barat (EN → ID)",
        "preset_movie_auto": "Film Auto-Detect (→ ID)",
        "preset_custom": "Kustom",
        "preset_anime_jp": "Anime / Film JP → ID",
        "preset_music_normal": "Musik Normal (Karaoke)",
        "preset_phonk_slowed": "Phonk / Slowed (Anti-Halusinasi)",
        "preset_recommend_auto": "Rekomendasi: model & bahasa dipilih otomatis",
        "preset_recommend_music_normal": "Rekomendasi: small + karaoke + bilingual",
        "preset_recommend_phonk_slowed": "Rekomendasi: turbo + karaoke + VAD longgar",
        "preset_recommend_movie_en": "Rekomendasi: turbo + Inggris → Indonesia",
        "preset_recommend_anime_jp": "Rekomendasi: turbo + Jepang → Indonesia",
        "preset_recommend_movie_auto": "Rekomendasi: turbo + deteksi bahasa otomatis",
        "preset_recommend_custom": "Manual: atur pilihan sesuai kebutuhan",
        "preset_recommend_auto_tip": "Preset seimbang untuk data campuran. Gunakan untuk lagu umum; model diperhalus berdasarkan tempo dan jenis media.",
        "preset_recommend_music_normal_tip": "Paling aman untuk lagu vokal biasa: Whisper small hemat VRAM, karaoke per kata aktif, dan terjemahan bilingual.",
        "preset_recommend_phonk_slowed_tip": "Whisper large-v3-turbo lebih stabil untuk vokal lambat, remix, atau rap padat. VAD longgar mengurangi kehilangan vokal.",
        "preset_recommend_movie_en_tip": "Pengaturan stabil untuk film/sitkom berbahasa Inggris dan terjemahan ke Indonesia.",
        "preset_recommend_anime_jp_tip": "Pengaturan stabil untuk anime Jepang. Gunakan trek audio yang benar bila video memiliki beberapa bahasa.",
        "preset_recommend_movie_auto_tip": "Mendeteksi bahasa film otomatis. Gunakan besar-v3-turbo untuk akurasi lebih tinggi pada dialog campuran.",
        "preset_recommend_custom_tip": "Tidak mengubah pengaturan lagi; pilih model, bahasa, VAD, dan sinkronisasi sendiri.",
        "chunk_progress_fmt": "Chunk {cur}/{total} • estimasi sisa {eta}",
        "settings_player_group": "Media Player Eksternal & Notifikasi",
        "settings_audio_player": "Player Audio:",
        "settings_audio_player_tip": "Perintah pemutar audio pilihan Anda (kosongkan atau 'default' untuk xdg-open).",
        "settings_video_player": "Player Video:",
        "settings_video_player_tip": "Perintah pemutar video pilihan Anda (mis. mpv, vlc, celluloid, atau 'default').",
        "settings_desktop_notif": "Kirim notifikasi desktop saat batch selesai",
        "notif_done_title": "SyncLingo — Proses Selesai",
        "notif_done_body": "Berhasil: {ok} • Generate: {gen} • Gagal: {fail} ({elapsed})",
        "edit_saved_log": "[EDIT] Perubahan manual disimpan (Auto-Backup aktif): {name}",
        "skip_override_label": "Lewati (Skip)",
        "btn_options": "Opsi ▾",
        "btn_options_tip": "Buka pengaturan lanjutan",
        "queue_summary_ctrl_a": "{shown} / {total} ditampilkan · Ctrl+A pilih semua",
        "tgl_target_only": "Hapus Bahasa Asli (Target Saja)",
        "tgl_target_only_tip": "Mengganti teks sumber dengan terjemahan target secara in-place setelah Auto-Backup otomatis.",
        "hint_target_only": "Hapus Bahasa Asli (Target Saja): mengganti teks sumber semua bahasa dengan terjemahan target secara in-place (Auto-Backup aktif).",
        "summary_fallback_lines": "Baris fallback (API): {count}",
        "opt_sec_lang": "Bahasa & Terjemahan",
        "opt_sec_sync": "Kualitas & Sinkronisasi",
        "opt_sec_safety": "Keamanan File & Aksi",
        "opt_src_label": "Bahasa Sumber",
        "opt_api_label": "Provider API",
        "preset_profile_universal": "LRC Kompatibel Universal",
        "preset_profile_enhanced": "Enhanced LRC Karaoke",
        "preset_profile_srt": "SRT Video Standar",
        "preset_profile_ass": "ASS Karaoke Video",
        "ctx_force_lang": "Paksa Bahasa Audio",
        "ctx_manual_lyrics": "Pilih/Cari Ulang Lirik Manual",
        "manual_lyrics_title": "Cari Ulang Lirik Manual",
        "manual_lyrics_prompt": "Masukkan query judul/artis atau tempel tautan/path lirik:",
        "override_saved_log": "[OVERRIDE] Preferensi per-file disimpan untuk {name}: {detail}",
        "reason_needs_check": "Alasan perlu cek",
    },
    "en": {
        # General & Header
        "app_title": "SyncLingo — AI Bilingual & Word Sync",
        "app_subtitle": "AI Bilingual & Word Sync",
        "mode_header": "PROCESSING MODE",
        "util_header": "UTILITIES & STORAGE",
        "mode_lyrics": "  Song Lyrics (.LRC)",
        "mode_lyrics_tip": "Switch to song lyrics mode (.lrc) for bilingual translation, word-level karaoke, drift repair, and audio auto-generation.",
        "mode_movie": "  Movie Subtitles (.SRT / .ASS)",
        "mode_movie_tip": "Switch to movie subtitles mode (.srt/.ass) with recursive search, softsub extraction, audio track picker, and Whisper large-v3-turbo.",
        "btn_backup_mgr": "  Backup Manager",
        "btn_backup_mgr_tip": "Inspect original backup files (.lrc_backup / .srt_backup) and restore them anytime.",
        "btn_cache_mgr": "  Translation Cache",
        "btn_cache_mgr_tip": "Manage local JSON translation cache to speed up processing and save API quota.",
        "btn_settings": "  Settings (GPU & API)",
        "btn_settings_tip": "Configure CUDA/CPU execution, drift safety threshold, API provider priority, and Circuit Breaker status.",
        "gpu_ready": "CUDA GPU Ready",
        "gpu_cpu": "CPU Mode",
        "gpu_tip": "Fast GPU hardware detection via nvidia-smi. PyTorch & Whisper are loaded only while processing and unloaded afterwards.",
        "whisper_label": "Whisper:",
        "whisper_tip": "Default model for this mode. In Lyrics mode, each row is automatically scored by model_selector (small / large-v3-turbo).",
        "ui_lang_tip": "Switch application interface language (Indonesian / English) without changing lyrics/subtitle translation target.",
        "guide_btn_tip": "Open a compact comparison guide on when to use Repair Drift, Force Re-align, and Force Regenerate.",
        # Toolbar
        "folder_placeholder": "Music or video collection directory...",
        "folder_tip": "Root folder scanned recursively. Press Enter to rescan.",
        "btn_browse": " Choose Folder",
        "btn_browse_tip": "Open a dialog to select your music or movie collection folder.",
        "btn_sub_folder": " Separate Subtitle Folder",
        "btn_sub_folder_active": " Sub: {name}",
        "btn_sub_folder_tip": "Optional: choose a separate folder containing .srt/.ass files stored away from the videos.",
        "btn_sub_folder_clear_tip": "Clear the separate subtitle folder selection.",
        "filter_placeholder": "Search title, artist, movie, or reason...",
        "filter_tip": "Filters the in-memory index instantly with zero disk re-reads.",
        "btn_start_batch": " Start Batch",
        "btn_start_batch_tip": "Process all checked items (bilingual translation, sync, or auto-generate for media missing text).",
        "btn_regenerate": " Regenerate",
        "btn_regenerate_tip": "Immediately ignore old text for selected/checked files, run Auto-Backup, and transcribe fresh from audio/video.",
        "btn_repair_drift": " Repair Drift",
        "btn_repair_drift_tip": "Lyrics only: fix stacked or shifted timestamps exceeding the drift threshold (default 2.5s).",
        "btn_extract_softsub": " Extract Softsub",
        "btn_extract_softsub_tip": "Extract embedded text subtitle stream (.srt/.ass) from the selected video via FFmpeg without GPU transcription.",
        "btn_safe_stop": "Safe Stop",
        "btn_safe_stop_tip": "Safely stop the queue after the current file/chunk finishes writing and free VRAM.",
        # Config Bar
        "tgl_bilingual": "Bilingual Translation",
        "tgl_bilingual_tip": "Append translated lines right below original lines without deleting the source text.",
        "src_auto": "Source: Auto",
        "src_en": "English (en)",
        "src_ja": "Japanese (ja)",
        "src_ko": "Korean (ko)",
        "src_zh": "Mandarin (zh)",
        "src_id": "Indonesian (id)",
        "src_tip": "Source text/audio language. Leave on Auto for automatic detection.",
        "tgt_id": "Target: ID",
        "tgt_en": "Target: EN",
        "tgt_ja": "Target: JA",
        "tgt_tip": "Target language for lyrics/subtitle translation (independent of UI language).",
        "api_auto": "API: Auto (Circuit Breaker)",
        "api_tip": "Preferred translation provider. Auto mode trips the Circuit Breaker if a provider hits limits.",
        "tgl_karaoke": "Word Karaoke (GPU)",
        "tgl_karaoke_tip": "Align word-level timestamps (<mm:ss.xx>) using GPU forced alignment.",
        "tempo_tip": "Estimated average vocal density from .lrc files in the current index.",
        "tgl_force_realign": "Force Re-align",
        "tgl_force_realign_tip": "Re-align timestamps even if the file is already marked GPU Aligned or Optimal.",
        "tgl_online_lyrics": "Fetch Online Lyrics (LRCLIB)",
        "tgl_online_lyrics_tip": "When a song has no .lrc file yet, try fetching it from LRCLIB online before falling back to Whisper.",
        "tgl_online_subtitles": "Fetch Online Subtitles (Free OpenSubtitles)",
        "tgl_online_subtitles_tip": "When a video has no .srt/.ass yet, try OpenSubtitles (optional free API key) before falling back to Whisper.",
        "settings_os_key_label": "OpenSubtitles API Key:",
        "settings_os_key_placeholder": "Optional — paste your free OpenSubtitles API key",
        "settings_os_key_tip": "Optional for Online Subtitle lookup in Movie/Anime mode. Create a free account at opensubtitles.com for your personal API key (stored locally).",
        "tgl_online_subtitles_need_key": "Fetch Online Subtitles (API key needed)",
        "dlg_os_key_title": "OpenSubtitles API Key Missing",
        "dlg_os_key_body": "To search free online movie/anime subtitles on OpenSubtitles, add your personal API key in Settings.\n\nIf you skip this now, SyncLingo will continue safely offline (internal subtitle extraction -> Whisper).",
        "dlg_os_key_open_settings": "Open Settings",
        "dlg_os_key_later": "Later",
        "settings_os_key_status_empty": "Status: Not set — online lookup will be skipped (offline fallback).",
        "settings_os_key_status_saved": "Status: Saved locally in SyncLingo config.",
        "settings_os_key_status_env": "Status: Active from OPENSUBTITLES_API_KEY environment variable.",
        "settings_os_key_link": "Get a free API key at <a href='https://www.opensubtitles.com/en/consumers'>opensubtitles.com</a>",
        "tgl_extract_sub": "Extract Softsub",
        "tgl_extract_sub_tip": "Automatically extract embedded text subtitle tracks (.mkv/.mp4) before translating.",
        "lbl_max_chars": "Max Chars/Line:",
        "spin_max_chars_tip": "Maximum characters per subtitle line (default 42, max 2 lines).",
        "lbl_audio_track": "Audio Track:",
        "combo_audio_track_tip": "Select which movie audio track Whisper transcribes (auto-probed via ffprobe).",
        "tgl_auto_backup": "Auto-Backup",
        "tgl_auto_backup_tip": "Save an untouched copy before a file is modified or regenerated for the first time.",
        "tgl_force_regen": "Force Regenerate",
        "tgl_force_regen_tip": "Batch option when clicking 'Start Batch': backup first, then regenerate all checked items from scratch.",
        # Contextual Hint
        "hint_default_lyrics": "Tip: Hover any toggle above to see what it does. 'Ready to Generate' items are auto-transcribed during Start Batch.",
        "hint_default_movie": "Tip: Movie mode defaults to large-v3-turbo (int8_float16) + VAD with 12-minute audio chunking for long videos.",
        "hint_bilingual": "Bilingual Translation: adds translated lines below originals via multi-provider API & Circuit Breaker.",
        "hint_karaoke": "Word Karaoke: aligns <mm:ss.xx> word timestamps from audio (prioritizing embedded lyrics if present).",
        "hint_force_realign": "Force Re-align: refreshes word timestamps on already-optimal files while keeping existing lyrics text.",
        "hint_force_regen": "Force Regenerate: applies only when clicking 'Start Batch' — ignores old text, backs up first, and transcribes fresh.",
        "hint_auto_backup": "Auto-Backup: original copies are safely kept in .lrc_backup / .srt_backup before overwriting.",
        "hint_extract_sub": "Extract Softsub: pulls embedded text subtitles from .mkv/.mp4 via FFmpeg — much faster than GPU transcription.",
        # Filter Chips & Table
        "select_all": "Select All",
        "select_all_tip": "Check or uncheck all items currently visible in the table.",
        "chip_all": "All ({n})",
        "chip_ready": "Ready to Generate ({n})",
        "chip_check": "Needs Check / Hallucination ({n})",
        "chip_clean": "Clean ({n})",
        "chip_all_tip": "Show all files in the current in-memory folder index.",
        "chip_ready_tip": "Show audio/video files missing lyrics or subtitle files.",
        "chip_check_tip": "Show files flagged for drift, errors, or repeated-word hallucination loops.",
        "chip_clean_tip": "Show files already marked Optimal or GPU Aligned with no detected issues.",
        "queue_summary": "{shown} / {total} files shown",
        "col_select": "Pick",
        "col_name": "File Name",
        "col_media": "Companion Media",
        "col_model": "AI Model",
        "col_lang_tempo": "Lang & Tempo",
        "col_status": "Status",
        "col_actions": "Actions",
        "col_select_tip": "Check rows to include in batch processing.",
        "col_name_tip": "Name of the lyrics (.lrc), subtitle (.srt/.ass), or media file.",
        "col_media_tip": "Paired audio/video status or detected internal softsub/audio track count.",
        "col_model_tip": "Automatic Whisper model from model_selector.py (click badge to override manually per row).",
        "col_lang_tempo_tip": "Detected language and vocal density (chars/sec) or dialogue count.",
        "col_status_tip": "Compact status badge. Hover over any badge for detailed reasoning.",
        "col_actions_tip": "Preview/Diff, Restore Backup, or Regenerate this file.",
        "model_badge_tip": "Auto decision: {reason}\nClick to override manually (Auto / small / large-v3-turbo).",
        "model_override_tip": "Manual override: {model}\nClick to switch back to Auto or another model.",
        # Status Badge
        "status_ready_generate": "Ready to Generate",
        "status_ready_generate_tip": "No companion text file (.lrc/.srt/.ass) yet. Ready for automatic Whisper transcription.",
        "status_optimal": "Optimal",
        "status_gpu_aligned": "GPU Aligned",
        "status_need_repair": "Needs Repair",
        "status_hallucination": "Needs Check",
        "status_processing": "Processing...",
        "status_ready_extract": "Ready to Extract",
        "status_unprocessed": "Unprocessed",
        "status_skipped": "Skipped",
        "status_no_subtitle": "No Subtitle",
        "status_generated": "Generated",
        "status_regenerated": "Regenerated",
        "status_failed": "Failed",
        # Context Menu & Row Actions
        "ctx_preview": "Preview Text",
        "ctx_diff": "Compare Diff",
        "ctx_regen": "Regenerate (Overwrite)",
        "ctx_extract": "Extract Internal Softsub",
        "ctx_restore": "Restore from Backup",
        "ctx_open_dir": "Open Containing Folder",
        "act_prev_tip": "Open text content in the Preview panel.",
        "act_restore_tip": "Restore this file to its original version from backup.",
        "act_regen_tip": "Regenerate this file from scratch using original audio/video (auto-backup first).",
        # Preview & Diff
        "preview_title": "Live Result Preview",
        "tab_preview": "Preview",
        "tab_diff": "Diff (Before ↔ After)",
        "btn_test_play": " Play Preview (5s)",
        "btn_test_stop": " Stop Preview",
        "btn_test_play_tip": "Play a 5-second audio/video snippet starting from the first lyric/dialogue line to check sync.",
        "preview_empty": "Select a row from the table on the left to inspect LRC / SRT / ASS contents...",
        "preview_missing": "Text file not available yet (status: Ready to Generate).\nClick 'Start Batch' or 'Regenerate' to transcribe via Whisper.",
        "diff_no_backup": "No backup file exists yet for comparison.\n'Before vs After' diff appears automatically after a file has been modified or regenerated.",
        "diff_identical": "Current file is identical to the original backup.",
        "diff_header": "Showing diff: Original Backup (red) ↔ Current File (green)\n",
        # Console Log
        "console_title": "Process Console Log (Real-Time)",
        "btn_clear_log": "Clear",
        "btn_clear_log_tip": "Clear all lines in this console log.",
        "log_startup": "[INFO] SyncLingo is ready (fast cold-start without loading PyTorch).",
        "log_lang_switched": "[UI] Interface language switched to: English.",
        "log_index_loaded": "[INDEX] Loaded {count} files into in-memory index ({elapsed:.0f} ms).",
        "log_rescan_done": "[DONE] Rescan complete.",
        # Mode Guide Dialog
        "guide_title": "Mode Guide & Feature Comparison",
        "guide_intro": "Pick the right action for your lyrics or subtitle files:",
        "guide_col_action": "Action / Option",
        "guide_col_when": "When to Use",
        "guide_col_effect": "Effect on File",
        "guide_repair_name": "Repair Drift",
        "guide_repair_when": "Lyrics text is correct, but timestamps stack up or drift > 2.5 seconds.",
        "guide_repair_effect": "Re-aligns only drifted lines anchored against the original backup.",
        "guide_realign_name": "Force Re-align",
        "guide_realign_when": "Text is accurate, but you want fresh word-level <mm:ss.xx> karaoke tags.",
        "guide_realign_effect": "Re-processes Optimal/GPU Aligned files while preserving existing lyric text.",
        "guide_regen_name": "Force Regenerate",
        "guide_regen_when": "Existing text is garbled, wrong language, incomplete, or stuck in hallucination loops.",
        "guide_regen_effect": "Backs up the old file first, then transcribes completely from scratch via Whisper.",
        "guide_note_models": "<b>Automatic Model Selection (RTX 3050 4 GB):</b><br>• <b>small (int8_float16):</b> normal vocals, instrumental/phonk (+ strict VAD).<br>• <b>large-v3-turbo (int8_float16):</b> rap/metal, slowed/reverb/remix, ≥ 19 chars/sec density, and all Movie mode files.",
        "btn_close": "Close",
        # Batch Summary Dialog
        "summary_title": "Batch Processing Summary",
        "summary_header": "Queue finished. AI model RAM & VRAM have been released.",
        "kpi_total": "Total Processed",
        "kpi_success": "Succeeded",
        "kpi_regen": "Generated",
        "kpi_skipped": "Skipped",
        "kpi_failed": "Failed",
        "kpi_time": "Total Time",
        "summary_err_label": "Failed Files Details:",
        "summary_err_col_file": "File Name",
        "summary_err_col_reason": "Short Reason",
        "btn_reselect_failed": "Reselect Failed",
        "btn_reselect_failed_tip": "Close this summary and check only failed files so you can retry immediately.",
        "btn_export_log": "Export Failure Log",
        "btn_export_log_tip": "Save the list of failed files and reasons to a .txt file.",
        "btn_close_summary": "Close Summary",
        # Confirmations & Warnings
        "msg_proc_running_title": "Process Running",
        "msg_proc_running_body": "Stop the running batch process before switching modes.",
        "msg_empty_queue_title": "Empty Queue",
        "msg_empty_queue_repair": "No checked files currently have status 'Needs Repair'.",
        "msg_empty_queue_all": "Select at least one file in the queue table.",
        "msg_confirm_regen_title": "Confirm Regenerate",
        "msg_confirm_regen_single": "Regenerate text for:\n{name}\n\nThe old file will be backed up first (if Auto-Backup is enabled), then transcribed from scratch.",
        "msg_confirm_regen_batch": "Regenerate {count} checked items from original audio/video using Whisper?\n\nExisting .lrc / .srt / .ass files will be backed up before overwriting.",
        "msg_no_media_title": "Audio/Video Not Found",
        "msg_no_media_body": "No matching audio/video file was found to transcribe from.",
        "msg_no_softsub_title": "No Softsub Found",
        "msg_no_softsub_body": "This video has no embedded text subtitle stream (.srt/.ass). Use Regenerate with Whisper instead.",
        "msg_close_confirm": "Batch processing is still running. Safely stop, finish the current file, and close?",
        "msg_backup_missing_title": "Backup Not Found",
        "msg_backup_missing_body": "No backup file exists for this item.",
        "export_saved_title": "Log Exported",
        "export_saved_body": "Failure log saved to:\n{path}",
        "audio_track_auto": "Auto (Track 0)",
        "audio_track_item": "Track {idx}: {lang}{title}",
        "status_instrumental": "Instrumental",
        "btn_open_player": " Open in Player",
        "btn_open_player_tip": "Open this media/subtitle in your preferred player (configured in Settings).",
        "btn_save_edit": " Save Edit",
        "btn_save_edit_tip": "Save manual edits from the Preview tab atomically (Auto-Backup enabled).",
        "preset_label": "Preset:",
        "preset_tip": "Apply a one-click configuration profile for your content type.",
        "preset_auto": "Auto (Tags / Filename)",
        "preset_movie_en": "English / Western Movie (EN → ID)",
        "preset_movie_auto": "Movie Auto-Detect (→ ID)",
        "preset_custom": "Custom",
        "preset_anime_jp": "Anime / Movie JP → ID",
        "preset_music_normal": "Normal Music (Karaoke)",
        "preset_phonk_slowed": "Phonk / Slowed (Anti-Hallucination)",
        "preset_recommend_auto": "Recommended: detect model and language automatically",
        "preset_recommend_music_normal": "Recommended: small + karaoke + bilingual",
        "preset_recommend_phonk_slowed": "Recommended: turbo + karaoke + relaxed VAD",
        "preset_recommend_movie_en": "Recommended: turbo + English → Indonesian",
        "preset_recommend_anime_jp": "Recommended: turbo + Japanese → Indonesian",
        "preset_recommend_movie_auto": "Recommended: turbo + auto language detection",
        "preset_recommend_custom": "Manual: configure settings yourself",
        "preset_recommend_auto_tip": "Balanced profile for mixed data. Suitable for common songs; model selection adapts to tempo and media type.",
        "preset_recommend_music_normal_tip": "Safe for ordinary vocal music: small Whisper model saves VRAM, word karaoke is enabled, and bilingual text is added.",
        "preset_recommend_phonk_slowed_tip": "Large-v3-turbo is more stable for slowed vocals, remixes, or dense rap. Relaxed VAD reduces missed speech.",
        "preset_recommend_movie_en_tip": "Stable profile for English movies/TV and Indonesian translation.",
        "preset_recommend_anime_jp_tip": "Stable profile for Japanese anime. Select the correct audio track if the video contains multiple languages.",
        "preset_recommend_movie_auto_tip": "Detects the movie language automatically and uses turbo for higher accuracy on mixed dialogue.",
        "preset_recommend_custom_tip": "Leaves subsequent choices manual: model, language, VAD, and synchronization.",
        "chunk_progress_fmt": "Chunk {cur}/{total} • est. {eta} left",
        "settings_player_group": "External Media Players & Notifications",
        "settings_audio_player": "Audio Player:",
        "settings_audio_player_tip": "Preferred audio player command (blank or 'default' uses xdg-open).",
        "settings_video_player": "Video Player:",
        "settings_video_player_tip": "Preferred video player command (e.g. mpv, vlc, celluloid, or 'default').",
        "settings_desktop_notif": "Send desktop notification when batch completes",
        "notif_done_title": "SyncLingo — Batch Complete",
        "notif_done_body": "OK: {ok} • Generated: {gen} • Failed: {fail} ({elapsed})",
        "edit_saved_log": "[EDIT] Manual edit saved (Auto-Backup active): {name}",
        "skip_override_label": "Skip",
        "btn_options": "Options ▾",
        "btn_options_tip": "Open advanced options",
        "queue_summary_ctrl_a": "{shown} / {total} shown · Ctrl+A select all",
        "tgl_target_only": "Remove Source Language (Target Only)",
        "tgl_target_only_tip": "Replaces source text with target translation in-place after creating an automatic backup.",
        "hint_target_only": "Remove Source Language (Target Only): replaces source text in any language with target translation in-place (Auto-Backup active).",
        "summary_fallback_lines": "Fallback lines (API): {count}",
        "opt_sec_lang": "Language & Translation",
        "opt_sec_sync": "Quality & Sync",
        "opt_sec_safety": "File Safety & Actions",
        "opt_src_label": "Source Language",
        "opt_api_label": "API Provider",
        "preset_profile_universal": "Universal Compatible LRC",
        "preset_profile_enhanced": "Enhanced Karaoke LRC",
        "preset_profile_srt": "Standard Video SRT",
        "preset_profile_ass": "Karaoke Video ASS",
        "ctx_force_lang": "Force Audio Language",
        "ctx_manual_lyrics": "Select/Re-search Lyrics Manually",
        "manual_lyrics_title": "Manual Lyrics Override",
        "manual_lyrics_prompt": "Enter title/artist query or paste a lyric URL/path:",
        "override_saved_log": "[OVERRIDE] Per-file preference saved for {name}: {detail}",
        "reason_needs_check": "Needs-check reason",
    },
}

_STATUS_KEY_MAP = {
    "Belum Ada Teks (Siap Generate)": "status_ready_generate",
    "Siap Generate": "status_ready_generate",
    "Ready to Generate": "status_ready_generate",
    "Optimal": "status_optimal",
    "GPU Aligned": "status_gpu_aligned",
    "Perlu Repair": "status_need_repair",
    "Needs Repair": "status_need_repair",
    "Perlu Cek": "status_hallucination",
    "Needs Check": "status_hallucination",
    "Memproses...": "status_processing",
    "Processing...": "status_processing",
    "Siap Ekstrak": "status_ready_extract",
    "Ready to Extract": "status_ready_extract",
    "Belum Diproses": "status_unprocessed",
    "Unprocessed": "status_unprocessed",
    "Dilewati": "status_skipped",
    "Skipped": "status_skipped",
    "Tanpa Subtitle": "status_no_subtitle",
    "No Subtitle": "status_no_subtitle",
    "Generated oleh Whisper": "status_generated",
    "Generated": "status_generated",
    "Di-generate Ulang": "status_regenerated",
    "Regenerated": "status_regenerated",
    "Instrumental": "status_instrumental",
    "Gagal": "status_failed",
    "Failed": "status_failed",
}


def load_ui_config() -> Dict[str, object]:
    """Membaca seluruh konfigurasi UI & sesi terakhir dari ~/.config/synclingo/ui_config.json."""
    try:
        with open(UI_CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data
    except (OSError, ValueError, TypeError):
        pass
    return {}


def save_ui_config(updates: Dict[str, object]) -> None:
    """Memperbarui sebagian/seluruh konfigurasi UI & sesi secara atomik."""
    try:
        current = load_ui_config()
        current.update(updates)
        os.makedirs(CONFIG_DIR, exist_ok=True)
        tmp = UI_CONFIG_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(current, f, ensure_ascii=False, indent=2)
        os.replace(tmp, UI_CONFIG_PATH)
    except OSError:
        pass


def load_saved_language() -> str:
    """Membaca preferensi bahasa UI terakhir dari ~/.config/synclingo/ui_config.json."""
    lang = str(load_ui_config().get("ui_language", "id")).strip().lower()
    return lang if lang in SUPPORTED_LANGUAGES else "id"


def save_language_preference(lang: str) -> None:
    """Menyimpan preferensi bahasa UI secara aman tanpa menimpa pengaturan sesi lain."""
    if lang not in SUPPORTED_LANGUAGES:
        return
    save_ui_config({"ui_language": lang})


class I18nManager:
    """Manajer bahasa UI ringan dengan callback live switch."""

    def __init__(self):
        self._lang: str = load_saved_language()
        self._listeners: List[Callable[[str], None]] = []

    @property
    def language(self) -> str:
        return self._lang

    def set_language(self, lang: str) -> None:
        lang = (lang or "id").strip().lower()
        if lang not in SUPPORTED_LANGUAGES or lang == self._lang:
            return
        self._lang = lang
        save_language_preference(lang)
        for cb in list(self._listeners):
            try:
                cb(lang)
            except Exception:
                pass

    def add_listener(self, callback: Callable[[str], None]) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[str], None]) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def tr(self, key: str, **kwargs) -> str:
        table = TRANSLATIONS.get(self._lang, TRANSLATIONS["id"])
        text = table.get(key) or TRANSLATIONS["id"].get(key) or key
        if kwargs:
            try:
                return text.format(**kwargs)
            except (KeyError, ValueError):
                return text
        return text

    def tr_status(self, raw_status: str) -> str:
        key = _STATUS_KEY_MAP.get(raw_status)
        if key:
            return self.tr(key)
        return raw_status


i18n = I18nManager()


def tr(key: str, **kwargs) -> str:
    return i18n.tr(key, **kwargs)


def tr_status(raw_status: str) -> str:
    return i18n.tr_status(raw_status)


def get_language() -> str:
    return i18n.language


def set_language(lang: str) -> None:
    i18n.set_language(lang)
