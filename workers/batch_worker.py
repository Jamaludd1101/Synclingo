"""
Worker QThread non-blocking untuk:
1. ScanDirectoryWorker: Memindai koleksi lagu/film secara rekursif lalu memperkaya metadata
   dengan core/model_selector.py & deteksi halusinasi melalui core/library_index.py.
2. BatchProcessWorker: Menjalankan terjemahan, forced alignment GPU CUDA,
   prioritas lirik tertanam, pengelompokan model (small -> cleanup -> large-v3-turbo),
   ekstraksi softsub film, repair drift, auto-generate, dan cleanup VRAM/RAM ketat.
"""

import os
import threading
import time
from pathlib import Path
from typing import Dict, List

from PySide6.QtCore import QThread, Signal

from ..core.backup_manager import BackupManager
from ..core.gpu_aligner import GPUForcedAligner, cleanup_gpu_memory
from ..core.library_index import (
    STATUS_READY_SHORT,
    enrich_item_metadata,
    get_file_signature,
    load_library_cache,
    save_library_cache,
    validate_output_file_on_disk,
)
from ..core.lrc_engine import (
    AUDIO_EXTENSIONS,
    STATUS_NO_TEXT,
    LRCEngine,
    scan_lyrics_directory,
)
from ..core.model_selector import (
    MODEL_SMALL,
    MODEL_TURBO,
    group_items_by_model,
    read_embedded_lyrics,
    strip_embedded_lyrics,
)
from ..core.srt_engine import (
    SUBTITLE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    SRTEngine,
    extract_softsub_only,
    strip_embedded_subtitles,
    probe_audio_tracks,
    scan_movie_directory,
    select_best_audio_track,
)
from ..core.online_lyrics import DEFAULT_NEG_CACHE_PATH, LRCLibClient
from ..core.online_subtitles import (
    DEFAULT_NEG_CACHE_PATH as DEFAULT_OS_NEG_CACHE_PATH,
    OpenSubtitlesClient,
)

READY_STATUSES = {STATUS_NO_TEXT, STATUS_READY_SHORT, "Belum Ada Teks (Siap Generate)", "Ready to Generate"}


class ScanDirectoryWorker(QThread):
    """Memindai folder koleksi lagu atau video di thread terpisah agar UI tetap responsif."""

    scan_finished = Signal(list)
    log_emitted = Signal(str)

    def __init__(
        self,
        base_folder: str,
        mode: str,
        filter_text: str,
        backup_manager: BackupManager,
        subtitle_folder: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self.base_folder = os.path.expanduser(base_folder)
        self.mode = mode  # 'lyrics' atau 'movie'
        self.filter_text = filter_text.strip()
        self.backup_manager = backup_manager
        self.subtitle_folder = (
            os.path.expanduser(subtitle_folder.strip()) if subtitle_folder else ""
        )
        self._stop_event = threading.Event()
        self._job_counter = 0

    def request_safe_stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        if not os.path.isdir(self.base_folder):
            self.log_emitted.emit(
                f"[PERINGATAN] Direktori tidak ditemukan: {self.base_folder}"
            )
            self.scan_finished.emit([])
            return

        if self.mode == "lyrics":
            raw_results = scan_lyrics_directory(
                base_folder=self.base_folder,
                backup_manager=self.backup_manager,
                filter_text="",  # Filter dilakukan di RAM via LibraryIndex
                stop_event=self._stop_event,
            )
        else:
            raw_results = scan_movie_directory(
                base_folder=self.base_folder,
                backup_manager=self.backup_manager,
                subtitle_folder=self.subtitle_folder,
                filter_text="",  # Filter dilakukan di RAM via LibraryIndex
                stop_event=self._stop_event,
            )

        cache = load_library_cache()
        cache_dirty = False
        cache_hits = 0
        enriched_results: List[Dict[str, str]] = []
        for item in raw_results:
            if self._stop_event.is_set():
                break
            path_key = os.path.abspath(item.get("path", ""))
            mtime_ns, fsize = get_file_signature(path_key)
            cached = cache.get(path_key)
            if (
                isinstance(cached, dict)
                and cached.get("mtime_ns") == mtime_ns
                and cached.get("size") == fsize
                and cached.get("mode") == self.mode
                and isinstance(cached.get("data"), dict)
            ):
                merged = dict(item)
                for ck, cv in cached["data"].items():
                    if ck not in ("has_backup",):
                        merged[ck] = str(cv)
                if merged.get("instrumental") == "1" and merged.get("status") in (
                    "Siap Generate",
                    "Belum Ada Teks",
                    "Belum Diproses",
                    "Tanpa Subtitle",
                    "Instrumental",
                ):
                    merged["status"] = "Instrumental"
                elif merged.get("hallucination") == "1" and merged.get("status") in (
                    "GPU Aligned",
                    "Optimal",
                    "Belum Diproses",
                    "Generated",
                ):
                    merged["status"] = "Perlu Cek"
                enriched_results.append(enrich_item_metadata(merged, mode=self.mode))
                cache_hits += 1
            else:
                enriched = enrich_item_metadata(item, mode=self.mode)
                enriched_results.append(enriched)
                if path_key and fsize > 0:
                    cache[path_key] = {
                        "mtime_ns": mtime_ns,
                        "size": fsize,
                        "mode": self.mode,
                        "data": {
                            k: enriched.get(k, "")
                            for k in (
                                "recommended_model",
                                "compute_type",
                                "strict_vad",
                                "model_reason",
                                "has_embedded_lyrics",
                                "musicbrainz_track_id",
                                "genre",
                                "hallucination",
                                "hallucination_reason",
                                "meta_title",
                                "meta_artist",
                                "meta_language",
                                "has_musicbrainz",
                            )
                        },
                    }
                    cache_dirty = True

        if cache_dirty:
            save_library_cache(cache)
        if cache_hits:
            self.log_emitted.emit(
                f"[CACHE] {cache_hits}/{len(enriched_results)} file dimuat instan dari library cache."
            )
        self.scan_finished.emit(enriched_results)


class BatchProcessWorker(QThread):
    """
    Worker QThread untuk eksekusi massal non-blocking:
    - Mengelompokkan item yang butuh Whisper via group_items_by_model() agar model
      small dan large-v3-turbo dimuat bergantian (hemat VRAM RTX 3050 4 GB).
    - Memprioritaskan lirik tertanam (embedded lyrics) untuk forced alignment.
    - Mendukung ekstraksi softsub film langsung tanpa GPU.
    """

    log_emitted = Signal(str)
    file_started = Signal(int, str)
    file_finished = Signal(int, str, str)
    progress_updated = Signal(int, int)
    chunk_progress = Signal(int, int, float)  # (cur, total, eta_sec)
    # (sukses, gagal, elapsed_sec, digenerate, dilewati, alasan_gagal, failed_items, fallback_lines)
    batch_completed = Signal(int, int, float, int, int, list, list, int)

    def __init__(
        self,
        items: List[Dict[str, str]],
        config: Dict,
        lrc_engine: LRCEngine,
        srt_engine: SRTEngine,
        gpu_aligner: GPUForcedAligner,
        parent=None,
    ):
        super().__init__(parent)
        self.items = items
        self.config = config
        self.lrc_engine = lrc_engine
        self.srt_engine = srt_engine
        self.gpu_aligner = gpu_aligner
        self._stop_event = threading.Event()
        self._job_counter = 0

    def request_safe_stop(self) -> None:
        """Meminta penghentian aman setelah file/chunk yang sedang ditulis selesai."""
        self._stop_event.set()
        self.log_emitted.emit(
            "[HENTI AMAN] Menunggu file/chunk yang sedang diproses selesai ditulis sebelum berhenti..."
        )

    def is_stop_requested(self) -> bool:
        return self._stop_event.is_set()

    def _resolve_transcribe_target(
        self, item: Dict[str, str], mode: str
    ) -> tuple[str, str, str, bool]:
        """Menentukan (media_path, output_format, output_path, is_overwrite)."""
        raw_path = item.get("path", "")
        media_path = item.get("media_path", "")
        original_path = item.get("original_path", raw_path)
        orig_ext = os.path.splitext(original_path)[1].lower()
        raw_ext = os.path.splitext(raw_path)[1].lower()

        if not media_path or not os.path.exists(media_path):
            if raw_ext in AUDIO_EXTENSIONS or raw_ext in VIDEO_EXTENSIONS:
                media_path = raw_path
            else:
                media_path = ""

        if mode == "lyrics" or os.path.splitext(media_path)[1].lower() in AUDIO_EXTENSIONS:
            output_format = "lrc"
            if orig_ext == ".lrc":
                output_path = original_path
            else:
                output_path = os.path.splitext(media_path)[0] + ".lrc" if media_path else ""
        else:
            if orig_ext in SUBTITLE_EXTENSIONS:
                output_format = orig_ext.lstrip(".")
                output_path = original_path
            else:
                output_format = "srt"
                output_path = os.path.splitext(media_path)[0] + ".srt" if media_path else ""

        is_overwrite = bool(output_path and os.path.exists(output_path))
        return media_path, output_format, output_path, is_overwrite

    def _build_execution_plan(
        self,
        items: List[Dict[str, str]],
        mode: str,
        generate_only: bool,
        repair_only: bool,
        use_gpu_word_sync: bool,
        softsub_only: bool,
        default_model: str,
        overrides: Dict[str, str],
    ) -> List[tuple[Dict[str, str], str, bool]]:
        """
        Mengembalikan daftar terurut (item, assigned_model, strict_vad).
        Item yang memakai Whisper dikelompokkan berdasarkan model (small dahulu,
        lalu large-v3-turbo) menggunakan group_items_by_model() agar minim swap VRAM.
        """
        if softsub_only:
            return [(it, "", False) for it in items]

        non_gpu_items: List[tuple[Dict[str, str], str, bool]] = []
        gpu_items: List[Dict[str, str]] = []

        for it in items:
            status = it.get("current_status", it.get("status", "Belum Diproses"))
            item_type = it.get("item_type", "")
            should_gen = (
                generate_only
                or status in READY_STATUSES
                or item_type in ("audio_missing_lrc", "video_missing_sub")
            )
            needs_gpu = should_gen or (mode == "lyrics" and (use_gpu_word_sync or repair_only))
            if needs_gpu:
                gpu_items.append(it)
            else:
                non_gpu_items.append((it, "", False))

        if not gpu_items:
            return non_gpu_items

        # Kelompokkan lewat core/model_selector.py
        selector_mode = "film" if mode == "movie" else "auto"
        item_lookup: Dict[str, List[Dict[str, str]]] = {}
        selector_inputs: List[tuple[str, float | None]] = []
        seen_keys = set()
        for it in gpu_items:
            target = it.get("media_path", "") or it.get("path", "")
            key = str(Path(target))
            item_lookup.setdefault(key, []).append(it)
            if key not in seen_keys:
                seen_keys.add(key)
                try:
                    tval = float(it.get("tempo_val", "0") or 0.0)
                    cps = tval if tval > 0 else None
                except ValueError:
                    cps = None
                selector_inputs.append((key, cps))

        grouped = group_items_by_model(
            selector_inputs,
            mode=selector_mode,
            overrides=overrides,
        )

        ordered_gpu: List[tuple[Dict[str, str], str, bool]] = []
        for model_name, entries in grouped:
            for path_obj, decision in entries:
                key = str(path_obj)
                for it in item_lookup.get(key, []):
                    # Jika mode film dan pengguna tidak meng-override, hormati default/turbo
                    chosen_model = model_name
                    if mode == "movie" and not overrides.get(it.get("path", "")) and not overrides.get(key):
                        chosen_model = default_model if default_model in (MODEL_SMALL, MODEL_TURBO) else MODEL_TURBO
                    ordered_gpu.append((it, chosen_model, bool(decision.strict_vad)))

        return non_gpu_items + ordered_gpu

    def run(self) -> None:
        t_start = time.time()
        total = len(self.items)
        sukses = 0
        gagal = 0
        dilewati = 0
        digenerate = 0
        alasan_gagal: List[str] = []
        failed_items: List[Dict[str, str]] = []
        fallback_lines = 0

        self.lrc_engine.log_callback = self.log_emitted.emit
        self.srt_engine.log_callback = self.log_emitted.emit
        self.gpu_aligner.log_callback = self.log_emitted.emit
        self.lrc_engine.translator.log_callback = self.log_emitted.emit

        mode = self.config.get("mode", "lyrics")
        base_folder = self.config.get("base_folder", "")
        repair_only = bool(self.config.get("repair_only", False))
        generate_only = bool(self.config.get("generate_only", False))
        softsub_only = bool(self.config.get("extract_softsub_only", False))
        strip_sub_only = bool(self.config.get("strip_softsub_only", False))
        strip_lyrics_only = bool(self.config.get("strip_embedded_lyrics_only", False))
        auto_backup = bool(self.config.get("auto_backup", True))
        whisper_model = str(
            self.config.get("whisper_model", MODEL_TURBO if mode == "movie" else MODEL_SMALL)
        )
        device = str(self.config.get("device", "auto"))
        source_lang = str(self.config.get("source_lang", "auto"))
        target_lang = str(self.config.get("target_lang", "id"))
        enable_bilingual = bool(self.config.get("enable_bilingual", True))
        target_only = bool(self.config.get("target_only", False))
        use_gpu_word_sync = bool(self.config.get("use_gpu_word_sync", True))
        force_realign = bool(self.config.get("force_realign", False))
        cfg_profile = str(self.config.get("lrc_profile", "") or "").strip()
        effective_profile = (
            cfg_profile
            if cfg_profile in ("bilingual_lengkap", "lrc_standar", "karaoke_bersih")
            else ("bilingual_lengkap" if use_gpu_word_sync else "lrc_standar")
        )
        if not use_gpu_word_sync:
            effective_profile = "lrc_standar"
        dry_run = bool(self.config.get("dry_run", False))
        enable_online_lyrics = bool(self.config.get("enable_online_lyrics", False))
        lrclib_client = (
            LRCLibClient(
                negative_cache_path=DEFAULT_NEG_CACHE_PATH,
                log_fn=self.log_emitted.emit,
            )
            if (enable_online_lyrics and mode == "lyrics")
            else None
        )
        enable_online_subtitles = bool(self.config.get("enable_online_subtitles", False))
        opensubtitles_api_key = str(self.config.get("opensubtitles_api_key", "") or "").strip()
        opensubtitles_client = (
            OpenSubtitlesClient(
                api_key=opensubtitles_api_key,
                negative_cache_path=DEFAULT_OS_NEG_CACHE_PATH,
                log_fn=self.log_emitted.emit,
            )
            if (enable_online_subtitles and mode == "movie")
            else None
        )
        extract_embedded = bool(self.config.get("extract_embedded", True))
        max_chars_per_line = int(self.config.get("max_chars_per_line", 42))
        raw_audio_track = self.config.get("audio_track_index", 0)
        audio_track_index = int(raw_audio_track if raw_audio_track is not None else 0)
        model_overrides: Dict[str, str] = dict(self.config.get("model_overrides", {}) or {})

        active_backup_mgr = (
            self.lrc_engine.backup_manager
            if mode == "lyrics"
            else self.srt_engine.backup_manager
        )

        execution_plan = self._build_execution_plan(
            items=self.items,
            mode=mode,
            generate_only=generate_only,
            repair_only=repair_only,
            use_gpu_word_sync=use_gpu_word_sync,
            softsub_only=(softsub_only or strip_sub_only or strip_lyrics_only),
            default_model=whisper_model,
            overrides=model_overrides,
        )

        active_loaded_model = ""
        try:
            for idx, (item, assigned_model, strict_vad) in enumerate(execution_plan):
                if dry_run:
                    row_idx = int(item.get("row", idx))
                    file_path = item.get("path", "")
                    if mode == "movie" and softsub_only:
                        plan_action = "Ekstrak Softsub"
                    elif mode == "lyrics" and (use_gpu_word_sync or repair_only):
                        plan_action = "LRCLIB -> Align GPU" if enable_online_lyrics else "Align per kata"
                    elif mode == "lyrics":
                        plan_action = "Terjemahkan / Rapikan LRC"
                    else:
                        plan_action = (
                            "OpenSubtitles -> Rapikan SRT/ASS"
                            if enable_online_subtitles
                            else "Terjemahkan / Rapikan Subtitle"
                        )
                    self.log_emitted.emit(
                        f"[DRY-RUN] {os.path.basename(file_path)} -> {plan_action}"
                    )
                    dilewati += 1
                    self.file_finished.emit(row_idx, file_path, "Simulasi")
                    continue

                if self.is_stop_requested():
                    dilewati += max(0, total - idx)
                    self.log_emitted.emit("[HENTI AMAN] Antrean dihentikan dengan aman.")
                    break

                row_idx = int(item["row"])
                file_path = item["path"]
                current_status = item.get("current_status", item.get("status", "Belum Diproses"))
                row_override = (
                    model_overrides.get(file_path)
                    or model_overrides.get(item.get("media_path", ""))
                    or item.get("model_override", "")
                )
                if str(row_override).strip().lower() == "skip":
                    dilewati += 1
                    self.log_emitted.emit(f"[LEWATI - SKIP] {os.path.basename(file_path)}")
                    self.file_finished.emit(row_idx, file_path, "Dilewati")
                    continue
                if not generate_only and item.get("status") == "Instrumental":
                    dilewati += 1
                    self.log_emitted.emit(
                        f"[INSTRUMENTAL] {os.path.basename(file_path)} dilewati (tercatat Instrumental di cache)."
                    )
                    self.file_finished.emit(row_idx, file_path, "Instrumental")
                    continue

                self.file_started.emit(row_idx, file_path)
                self.progress_updated.emit(idx, total)

                item_type_cur = item.get("item_type", "")
                will_generate_cur = (
                    generate_only
                    or current_status in READY_STATUSES
                    or item_type_cur in ("audio_missing_lrc", "video_missing_sub")
                )
                # Bersihkan VRAM sebelum berpindah kelompok model (small -> large-v3-turbo)
                if assigned_model and assigned_model != active_loaded_model:
                    if active_loaded_model:
                        self.log_emitted.emit(
                            f"[VRAM] Melepas model '{active_loaded_model}' sebelum memuat '{assigned_model}'..."
                        )
                        self.gpu_aligner.unload_model()
                        cleanup_gpu_memory()
                    try:
                        self.gpu_aligner.ensure_model_loaded(
                            model_name=assigned_model,
                            device=device,
                            prefer_faster=will_generate_cur,
                        )
                        active_loaded_model = assigned_model
                    except Exception as exc:
                        self.log_emitted.emit(
                            f"[MODEL] Gagal memuat Whisper '{assigned_model}': {exc}"
                        )
                        active_loaded_model = ""

                result_path = file_path
                try:
                    if softsub_only:
                        video_target = item.get("media_path", "") or file_path
                        extracted = extract_softsub_only(
                            video_path=video_target,
                            log_callback=self.log_emitted.emit,
                            source_lang=source_lang,
                            target_lang=target_lang,
                        )
                        if extracted:
                            result_path = extracted
                            digenerate += 1
                            new_status = "Generated"
                        else:
                            dilewati += 1
                            new_status = current_status
                        self.file_finished.emit(row_idx, result_path, new_status)
                        continue

                    if strip_sub_only:
                        video_target = item.get("media_path", "") or file_path
                        ext_sub = file_path if os.path.splitext(file_path)[1].lower() in SUBTITLE_EXTENSIONS else None
                        ok_strip = strip_embedded_subtitles(
                            video_path=video_target,
                            required_external_sub=ext_sub,
                            log_callback=self.log_emitted.emit,
                        )
                        if ok_strip:
                            sukses += 1
                        else:
                            dilewati += 1
                        self.file_finished.emit(row_idx, result_path, current_status)
                        continue

                    if strip_lyrics_only:
                        audio_target = item.get("media_path", "") or file_path
                        lrc_cand = file_path if os.path.splitext(file_path)[1].lower() == ".lrc" else f"{os.path.splitext(audio_target)[0]}.lrc"
                        if not os.path.isfile(lrc_cand) or os.path.getsize(lrc_cand) <= 0:
                            self.log_emitted.emit(
                                f"[LEWATI - HAPUS LIRIK] File .lrc eksternal belum ada/kosong untuk {os.path.basename(audio_target)}"
                            )
                            dilewati += 1
                        elif strip_embedded_lyrics(audio_target):
                            self.log_emitted.emit(
                                f"[HAPUS LIRIK OK] Lirik tertanam dihapus dari {os.path.basename(audio_target)}"
                            )
                            sukses += 1
                        else:
                            self.log_emitted.emit(
                                f"[LEWATI - HAPUS LIRIK] Tidak ada lirik tertanam atau gagal pada {os.path.basename(audio_target)}"
                            )
                            dilewati += 1
                        self.file_finished.emit(row_idx, result_path, current_status)
                        continue

                    media_path, out_fmt, out_path, is_overwrite = (
                        self._resolve_transcribe_target(item, mode)
                    )
                    missing_target = bool(out_path and not os.path.exists(out_path))
                    should_generate = (
                        generate_only
                        or current_status in READY_STATUSES
                        or item.get("item_type", "") in ("audio_missing_lrc", "video_missing_sub")
                        or (missing_target and not softsub_only)
                    )
                    if should_generate:
                        if not media_path:
                            gagal += 1
                            reason = "File audio/video pendamping tidak ditemukan"
                            alasan_gagal.append(f"{os.path.basename(file_path)}: {reason}")
                            failed_items.append(
                                {
                                    "row": str(row_idx),
                                    "path": file_path,
                                    "filename": os.path.basename(file_path),
                                    "reason": reason,
                                }
                            )
                            new_status = "Gagal"
                            self.log_emitted.emit(
                                f"[GAGAL - MEDIA TIDAK ADA] {os.path.basename(file_path)}"
                            )
                        else:
                            generated = None
                            did_transcribe_media = False
                            # Prioritaskan lirik tertanam hanya bila benar-benar ada teksnya
                            if (
                                mode == "lyrics"
                                and out_fmt == "lrc"
                                and item.get("has_embedded_lyrics") == "1"
                            ):
                                embedded_text = read_embedded_lyrics(media_path)
                                if embedded_text.strip():
                                    self.log_emitted.emit(
                                        f"[EMBEDDED] Lirik tertanam ditemukan pada {os.path.basename(media_path)}, menjalankan forced alignment..."
                                    )
                                    generated = self.gpu_aligner.align_embedded_lyrics(
                                        media_path=media_path,
                                        embedded_text=embedded_text,
                                        base_folder=base_folder,
                                        model_name=assigned_model or whisper_model,
                                        device=device,
                                        source_lang=source_lang,
                                        target_lang=target_lang,
                                        enable_bilingual=enable_bilingual,
                                        create_backup=auto_backup,
                                        stop_check=self.is_stop_requested,
                                        profile=effective_profile,
                                    )

                            # Prioritas online (LRCLIB) bila diaktifkan & belum ada lirik tertanam
                            if (
                                mode == "lyrics"
                                and out_fmt == "lrc"
                                and not generated
                                and lrclib_client is not None
                                and not self.is_stop_requested()
                            ):
                                self.log_emitted.emit(
                                    f"[LRCLIB] Mencari lirik online: {os.path.basename(media_path)}..."
                                )
                                self._job_counter += 1
                                cur_job = (self._job_counter, os.path.abspath(media_path))
                                lrclib_match = lrclib_client.fetch_for_audio(
                                    audio_path=media_path,
                                    stop_check=self.is_stop_requested,
                                )
                                if (
                                    lrclib_match is not None
                                    and not self.is_stop_requested()
                                    and cur_job == (self._job_counter, os.path.abspath(media_path))
                                ):
                                    if lrclib_match.kind == "synced":
                                        saved_lrc = lrclib_client.save_synced_match(
                                            audio_path=media_path,
                                            match=lrclib_match,
                                            backup_manager=active_backup_mgr,
                                            base_folder=base_folder,
                                            create_backup=auto_backup,
                                            output_path=out_path,
                                        )
                                        if saved_lrc:
                                            self.log_emitted.emit(
                                                f"[LRCLIB OK] {os.path.basename(media_path)} -> {lrclib_match.artist_name} - {lrclib_match.track_name} ({lrclib_match.source})"
                                            )
                                            if use_gpu_word_sync:
                                                self.log_emitted.emit(
                                                    f"[LRCLIB -> ALIGN] Menyelaraskan kata & terjemahan: {os.path.basename(saved_lrc)}..."
                                                )
                                                self.gpu_aligner.align_lrc_file(
                                                    lrc_path=saved_lrc,
                                                    base_folder=base_folder,
                                                    model_name=assigned_model or whisper_model,
                                                    device=device,
                                                    source_lang=source_lang,
                                                    target_lang=target_lang,
                                                    enable_bilingual=enable_bilingual,
                                                    target_only=target_only,
                                                    force=True,
                                                    create_backup=False,
                                                    stop_check=self.is_stop_requested,
                                                    profile=effective_profile,
                                                )
                                            elif enable_bilingual or target_only:
                                                self.log_emitted.emit(
                                                    f"[LRCLIB -> TERJEMAH] Menerjemahkan lirik: {os.path.basename(saved_lrc)}..."
                                                )
                                                self.lrc_engine.process_file(
                                                    lrc_path=saved_lrc,
                                                    base_folder=base_folder,
                                                    enable_bilingual=enable_bilingual,
                                                    target_only=target_only,
                                                    enable_word_sync=False,
                                                    source_lang=source_lang,
                                                    target_lang=target_lang,
                                                    create_backup=False,
                                                    stop_check=self.is_stop_requested,
                                                    profile="lrc_standar",
                                                )
                                            generated = saved_lrc
                                    elif lrclib_match.kind == "plain" and lrclib_match.plain_lyrics.strip():
                                        self.log_emitted.emit(
                                            f"[LRCLIB PLAIN -> ALIGN] {os.path.basename(media_path)}: menjalankan forced alignment stable-ts..."
                                        )
                                        generated = self.gpu_aligner.align_embedded_lyrics(
                                            media_path=media_path,
                                            embedded_text=lrclib_match.plain_lyrics,
                                            base_folder=base_folder,
                                            model_name=assigned_model or whisper_model,
                                            device=device,
                                            source_lang=source_lang,
                                            target_lang=target_lang,
                                            enable_bilingual=enable_bilingual,
                                            create_backup=auto_backup,
                                            stop_check=self.is_stop_requested,
                                            profile=effective_profile,
                                        )

                            # Prioritas online (OpenSubtitles) untuk video bila diaktifkan & belum ada subtitle
                            if (
                                mode == "movie"
                                and out_fmt in ("srt", "ass")
                                and not generated
                                and opensubtitles_client is not None
                                and not self.is_stop_requested()
                            ):
                                self.log_emitted.emit(
                                    f"[OPENSUBTITLES] Mencari subtitle online: {os.path.basename(media_path)}..."
                                )
                                os_langs = "id,en" if target_lang == "id" else f"{target_lang},en"
                                self._job_counter += 1
                                cur_job = (self._job_counter, os.path.abspath(media_path))
                                saved_sub = opensubtitles_client.fetch_and_save_for_video(
                                    video_path=media_path,
                                    output_path=out_path,
                                    backup_manager=active_backup_mgr,
                                    base_folder=base_folder,
                                    languages=os_langs,
                                    create_backup=auto_backup,
                                    stop_check=self.is_stop_requested,
                                )
                                if (
                                    saved_sub
                                    and not self.is_stop_requested()
                                    and cur_job == (self._job_counter, os.path.abspath(media_path))
                                ):
                                    if enable_bilingual or target_only:
                                        self.log_emitted.emit(
                                            f"[OPENSUBTITLES -> TERJEMAH] Memproses subtitle: {os.path.basename(saved_sub)}..."
                                        )
                                        self.srt_engine.process_item(
                                            item_path=saved_sub,
                                            base_folder=base_folder,
                                            enable_bilingual=enable_bilingual,
                                            target_only=target_only,
                                            extract_embedded=False,
                                            max_chars_per_line=max_chars_per_line,
                                            source_lang=source_lang,
                                            target_lang=target_lang,
                                            create_backup=False,
                                            stop_check=self.is_stop_requested,
                                        )
                                    generated = saved_sub

                            # Jalur transkripsi murni bila file teks belum ada & tanpa lirik tertanam
                            is_manual_instr_retry = bool(generate_only and item.get("status") == "Instrumental")
                            if not generated:
                                if is_manual_instr_retry:
                                    self.log_emitted.emit(
                                        f"[INSTRUMENTAL RETRY] {os.path.basename(media_path)}: menjalankan Generate Ulang dengan VAD nonaktif..."
                                    )
                                eff_audio_idx = audio_track_index
                                if mode == "movie" and eff_audio_idx < 0:
                                    eff_audio_idx = select_best_audio_track(
                                        probe_audio_tracks(media_path),
                                        preferred_lang=source_lang if source_lang != "auto" else "",
                                    )
                                generated = self.gpu_aligner.transcribe_media(
                                    media_path=media_path,
                                    base_folder=base_folder,
                                    model_name=assigned_model or whisper_model,
                                    device=device,
                                    source_lang=source_lang,
                                    output_format=out_fmt,
                                    output_path=out_path,
                                    create_backup=auto_backup,
                                    backup_manager=active_backup_mgr,
                                    stop_check=self.is_stop_requested,
                                    strict_vad=strict_vad,
                                    audio_track_index=eff_audio_idx,
                                    resume_partial=not generate_only,
                                    chunk_progress_callback=self.chunk_progress.emit,
                                    vad_enabled=not is_manual_instr_retry,
                                    profile=effective_profile,
                                )
                                did_transcribe_media = bool(generated)
                            if generated:
                                if (
                                    did_transcribe_media
                                    and (enable_bilingual or target_only)
                                    and not self.is_stop_requested()
                                ):
                                    if mode == "lyrics" and out_fmt == "lrc":
                                        self.log_emitted.emit(
                                            f"[GENERATE -> TERJEMAH] Memproses terjemahan: {os.path.basename(generated)}..."
                                        )
                                        self.lrc_engine.process_file(
                                            lrc_path=generated,
                                            base_folder=base_folder,
                                            enable_bilingual=enable_bilingual,
                                            target_only=target_only,
                                            enable_word_sync=use_gpu_word_sync,
                                            source_lang=source_lang,
                                            target_lang=target_lang,
                                            create_backup=False,
                                            stop_check=self.is_stop_requested,
                                            profile=effective_profile,
                                        )
                                    elif mode == "movie" and out_fmt in ("srt", "ass"):
                                        self.log_emitted.emit(
                                            f"[GENERATE -> TERJEMAH] Memproses terjemahan subtitle: {os.path.basename(generated)}..."
                                        )
                                        self.srt_engine.process_item(
                                            item_path=generated,
                                            base_folder=base_folder,
                                            enable_bilingual=enable_bilingual,
                                            target_only=target_only,
                                            extract_embedded=False,
                                            max_chars_per_line=max_chars_per_line,
                                            source_lang=source_lang,
                                            target_lang=target_lang,
                                            create_backup=False,
                                            stop_check=self.is_stop_requested,
                                        )
                                result_path = generated
                                digenerate += 1
                                # Validasi ulang dari disk memakai validator tunggal yang sama dengan scan awal
                                try:
                                    _dur_sec = float(item.get("duration_sec") or 0.0)
                                except (TypeError, ValueError):
                                    _dur_sec = 0.0
                                disk_check = validate_output_file_on_disk(
                                    result_path, media_duration_sec=_dur_sec
                                )
                                if disk_check.get("valid") == "0":
                                    new_status = "Perlu Cek"
                                    self.log_emitted.emit(
                                        f"[VALIDASI DISK] {os.path.basename(result_path)} -> Perlu Cek ({disk_check.get('repair_reason', '')})"
                                    )
                                else:
                                    new_status = "Di-generate Ulang" if is_overwrite else "Generated"
                                if item.get("instrumental") == "1" or item.get("status") == "Instrumental":
                                    try:
                                        cache_now = load_library_cache()
                                        p_key = os.path.abspath(file_path)
                                        if p_key in cache_now and isinstance(cache_now[p_key].get("data"), dict):
                                            cache_now[p_key]["data"]["instrumental"] = "0"
                                            cache_now[p_key]["data"]["instrumental_reason"] = ""
                                            save_library_cache(cache_now)
                                    except Exception:
                                        pass
                            elif self.is_stop_requested():
                                dilewati += 1
                                new_status = "Dilewati"
                            elif getattr(self.gpu_aligner, "last_status", "") == "Instrumental":
                                dilewati += 1
                                new_status = "Instrumental"
                                reason_inst = getattr(
                                    self.gpu_aligner,
                                    "last_error",
                                    "Tidak ada vokal terdeteksi setelah 2 lapis pengecekan VAD",
                                )
                                try:
                                    cache_now = load_library_cache()
                                    p_key = os.path.abspath(file_path)
                                    mtime_ns, fsize = get_file_signature(p_key)
                                    entry = cache_now.get(p_key)
                                    if not isinstance(entry, dict):
                                        entry = {"mtime_ns": mtime_ns, "size": fsize, "mode": mode, "data": {}}
                                    entry["mtime_ns"] = mtime_ns
                                    entry["size"] = fsize
                                    entry["mode"] = mode
                                    entry.setdefault("data", {})["instrumental"] = "1"
                                    entry["data"]["instrumental_reason"] = reason_inst
                                    cache_now[p_key] = entry
                                    save_library_cache(cache_now)
                                except Exception:
                                    pass
                            else:
                                gagal += 1
                                reason = getattr(self.gpu_aligner, "last_error", "") or (
                                    "Transkripsi Whisper tidak menghasilkan baris valid"
                                )
                                alasan_gagal.append(f"{os.path.basename(file_path)}: {reason}")
                                failed_items.append(
                                    {
                                        "row": str(row_idx),
                                        "path": file_path,
                                        "filename": os.path.basename(file_path),
                                        "reason": reason,
                                    }
                                )
                                new_status = "Gagal"
                                self.log_emitted.emit(
                                    f"[GAGAL] {os.path.basename(file_path)}: {reason}"
                                )

                    elif mode == "lyrics":
                        if use_gpu_word_sync or repair_only:
                            res = self.gpu_aligner.align_lrc_file(
                                lrc_path=file_path,
                                base_folder=base_folder,
                                model_name=assigned_model or whisper_model,
                                device=device,
                                source_lang=source_lang,
                                target_lang=target_lang,
                                enable_bilingual=enable_bilingual,
                                target_only=target_only,
                                force=force_realign,
                                repair_only=repair_only,
                                create_backup=auto_backup,
                                stop_check=self.is_stop_requested,
                                profile=effective_profile,
                            )
                            if res == "OK":
                                sukses += 1
                                try:
                                    _dur_sec = float(item.get("duration_sec") or 0.0)
                                except (TypeError, ValueError):
                                    _dur_sec = 0.0
                                _ref_txt = ""
                                try:
                                    _bkp_p = self.gpu_aligner.backup_manager.get_backup_path(
                                        result_path, base_folder
                                    )
                                    if _bkp_p and os.path.isfile(_bkp_p):
                                        with open(_bkp_p, "r", encoding="utf-8", errors="ignore") as _bf:
                                            _ref_txt = _bf.read(64 * 1024)
                                except Exception:
                                    _ref_txt = ""
                                disk_check = validate_output_file_on_disk(
                                    result_path,
                                    media_duration_sec=_dur_sec,
                                    reference_text=_ref_txt,
                                )
                                if disk_check.get("valid") == "0":
                                    new_status = "Perlu Cek"
                                    self.log_emitted.emit(
                                        f"[VALIDASI DISK] {os.path.basename(result_path)} -> Perlu Cek ({disk_check.get('repair_reason', '')})"
                                    )
                                elif getattr(self.gpu_aligner, "last_align_used_fallback", False):
                                    new_status = "Perlu Cek"
                                    fb_reason = getattr(
                                        self.gpu_aligner, "last_align_fallback_reason", "Fallback timestamp"
                                    )
                                    self.log_emitted.emit(
                                        f"[FALLBACK] {os.path.basename(result_path)} -> Perlu Cek ({fb_reason})"
                                    )
                                else:
                                    new_status = "GPU Aligned"
                            elif res == "SKIPPED":
                                dilewati += 1
                                new_status = current_status
                            else:
                                gagal += 1
                                reason = "hasil alignment gagal"
                                alasan_gagal.append(f"{os.path.basename(file_path)}: {reason}")
                                failed_items.append(
                                    {
                                        "row": str(row_idx),
                                        "path": file_path,
                                        "filename": os.path.basename(file_path),
                                        "reason": reason,
                                    }
                                )
                                new_status = "Gagal"
                        else:
                            changed = self.lrc_engine.process_file(
                                lrc_path=file_path,
                                base_folder=base_folder,
                                enable_bilingual=enable_bilingual,
                                target_only=target_only,
                                enable_word_sync=False,
                                source_lang=source_lang,
                                target_lang=target_lang,
                                create_backup=auto_backup,
                                stop_check=self.is_stop_requested,
                                profile="lrc_standar",
                            )
                            if changed:
                                sukses += 1
                                try:
                                    _dur_sec = float(item.get("duration_sec") or 0.0)
                                except (TypeError, ValueError):
                                    _dur_sec = 0.0
                                disk_check = validate_output_file_on_disk(
                                    result_path, media_duration_sec=_dur_sec
                                )
                                if disk_check.get("valid") == "0":
                                    new_status = "Perlu Cek"
                                    self.log_emitted.emit(
                                        f"[VALIDASI DISK] {os.path.basename(result_path)} -> Perlu Cek ({disk_check.get('repair_reason', '')})"
                                    )
                                else:
                                    new_status = "Optimal"
                            else:
                                dilewati += 1
                                new_status = current_status
                    else:
                        changed = self.srt_engine.process_item(
                            item_path=file_path,
                            base_folder=base_folder,
                            enable_bilingual=enable_bilingual,
                            target_only=target_only,
                            extract_embedded=extract_embedded,
                            max_chars_per_line=max_chars_per_line,
                            source_lang=source_lang,
                            target_lang=target_lang,
                            create_backup=auto_backup,
                            stop_check=self.is_stop_requested,
                        )
                        if changed:
                            sukses += 1
                            try:
                                _dur_sec = float(item.get("duration_sec") or 0.0)
                            except (TypeError, ValueError):
                                _dur_sec = 0.0
                            disk_check = validate_output_file_on_disk(
                                result_path, media_duration_sec=_dur_sec
                            )
                            if disk_check.get("valid") == "0":
                                new_status = "Perlu Cek"
                                self.log_emitted.emit(
                                    f"[VALIDASI DISK] {os.path.basename(result_path)} -> Perlu Cek ({disk_check.get('repair_reason', '')})"
                                )
                            else:
                                new_status = "Optimal"
                            fallback_lines += int(getattr(self.srt_engine, "last_fallback_count", 0))
                        else:
                            dilewati += 1
                            new_status = current_status

                    self.file_finished.emit(row_idx, result_path, new_status)
                except Exception as e:
                    gagal += 1
                    reason = str(e)
                    alasan_gagal.append(f"{os.path.basename(file_path)}: {reason}")
                    failed_items.append(
                        {
                            "row": str(row_idx),
                            "path": file_path,
                            "filename": os.path.basename(file_path),
                            "reason": reason,
                        }
                    )
                    self.log_emitted.emit(f"[GAGAL] {os.path.basename(file_path)}: {reason}")
                    self.file_finished.emit(row_idx, file_path, "Gagal")
        except Exception as fatal_exc:
            gagal += max(1, total - (sukses + digenerate + dilewati + gagal))
            alasan_gagal.append(f"Kesalahan sistem: {fatal_exc}")
            self.log_emitted.emit(f"[ERROR FATAL] {fatal_exc}")
        finally:
            self.gpu_aligner.unload_model()
            cleanup_gpu_memory()
            self.progress_updated.emit(total, total)
            elapsed = time.time() - t_start
            self.batch_completed.emit(
                sukses,
                gagal,
                elapsed,
                digenerate,
                dilewati,
                alasan_gagal,
                failed_items,
                fallback_lines,
            )
