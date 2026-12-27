"""
Mesin Word-Level Forced Alignment & Auto-Transcribe (int8_float16 + VAD + Anti-Halusinasi).
Fitur utama:
- Lazy-loading penuh untuk torch, faster-whisper, stable-ts, dan whisper agar cold-start < 1 detik
- Kuantisasi int8_float16 (optimal untuk NVIDIA RTX 3050 VRAM 4096 MB) dengan fallback aman
- condition_on_previous_text=False & VAD (lebih ketat bila strict_vad=True)
- Filter pasca-transkripsi anti-halusinasi (buang pengulangan kata/suku kata > 4x beruntun)
- Prioritas lirik tertanam (embedded lyrics) untuk forced alignment sebelum transkripsi penuh
- Pemrosesan bertahap per chunk (12 menit via ffmpeg) untuk film/video berdurasi panjang
- Pembersihan VRAM & RAM agresif (del, gc.collect, torch.cuda.empty_cache) di blok finally
"""

import gc
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import nullcontext
from types import SimpleNamespace
from .word_matcher import match_line_words
from typing import Callable, Dict, List, Optional, Tuple

from .backup_manager import BackupManager, decode_text_bytes
from .library_index import is_hallucinated_line
from .lrc_engine import (
    LINE_PATTERN,
    LRCProfile,
    OFFSET_TAG_PATTERN,
    SINGLE_TS_PATTERN,
    apply_lrc_offset,
    parse_lrc_offset_ms,
    SKIP_WORDS,
    TAG_MARKER_GPU,
    VOCAL_PREFIX_PATTERN,
    WORD_TS_PATTERN,
    cari_audio_pendamping,
    cek_drift_lrc,
    format_baris_terjemahan,
    format_baris_ts,
    format_kata_ts,
    MIN_WORD_GAP_SEC,
    format_closing_timestamp,
    deduplicate_and_merge_entries,
    reinsert_backing_vocals,
    sanitize_lrc_lines,
    strip_backing_vocals,
    trim_intro_stretch_and_word_duration,
    strip_trailing_blank_timestamps,
    format_lrc_metadata_headers,
    hitung_kecepatan_vokal,
    normalisasi_profil_lrc,
    parse_detik,
    sisipkan_timestamp_kata,
)
from .model_selector import DEFAULT_COMPUTE_TYPE, MODEL_SMALL, MODEL_TURBO, extract_media_metadata_fallback
from .srt_engine import (
    build_ffmpeg_audio_extract_cmd,
    clamp_subtitle_duration,
    format_srt_seconds,
    probe_media_streams,
    wrap_subtitle_lines,
)
from .translator import MultiProviderTranslator

WHISPER_LYRICS_INITIAL_PROMPT = (
    "Lyrics transcription with clean line breaks, standard capitalization, "
    "minimal punctuation, and background vocals or ad-libs enclosed in "
    "parentheses like (yeah) or (oh-oh)."
)

# Referensi modul berat tetap None saat cold-start (lazy import)
torch = None
stable_whisper = None
whisper = None
faster_whisper_cls = None


def clean_external_process_env() -> Dict[str, str]:
    """Menghapus library path bundel agar FFmpeg/FFprobe memakai pustaka sistem yang cocok."""
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("LD_LIBRARY_PATH_64", None)
    original_ld_path = env.pop("LD_LIBRARY_PATH_ORIG", None)
    if original_ld_path:
        env["LD_LIBRARY_PATH"] = original_ld_path
    return env


def _patch_pyav_metadata_errors() -> None:
    """Adapts PyAV 19+, whose av.open/av.container.open no longer accept metadata_errors, to faster-whisper 1.2.x."""
    import sys

    def _wrap_open(target_obj, attr_name: str = "open") -> None:
        if target_obj is None or not hasattr(target_obj, attr_name):
            return
        cur = getattr(target_obj, attr_name)
        if getattr(cur, "_synclingo_compat_open", False):
            return
        orig = cur

        def compat_open(file, mode="r", **kwargs):
            kwargs.pop("metadata_errors", None)
            return orig(file, mode=mode, **kwargs)

        setattr(compat_open, "_synclingo_compat_open", True)
        try:
            setattr(target_obj, attr_name, compat_open)
        except Exception:
            pass

    try:
        import av
        _wrap_open(av, "open")
        _wrap_open(getattr(av, "container", None), "open")
        av._synclingo_metadata_errors_patched = True
    except Exception:
        pass

    fw_audio = sys.modules.get("faster_whisper.audio")
    if fw_audio is not None:
        fw_av = getattr(fw_audio, "av", None)
        if fw_av is not None:
            _wrap_open(fw_av, "open")
            _wrap_open(getattr(fw_av, "container", None), "open")

KATA_KHAS_ID = {
    "yang", "dan", "aku", "kamu", "kau", "tidak", "tak", "ini", "itu",
    "dengan", "untuk", "dari", "dalam", "cinta", "hati", "kita", "bisa",
    "ada", "sudah", "pernah", "akan", "juga", "tapi", "tetapi", "karena",
    "semua", "selalu", "jangan", "bila", "jika", "saat", "waktu", "rindu",
    "pergi", "datang", "hidup", "mati", "sakit", "luka", "harus", "ingin",
    "mungkin", "hanya", "lagi", "masih", "belum", "apa", "siapa",
}
KATA_KHAS_EN = {
    "the", "and", "you", "my", "for", "with", "that", "your", "love",
    "don't", "i'm", "you're", "it's", "all", "have", "not", "are", "but",
    "what", "when", "can", "just", "know", "like", "now", "out", "down",
    "get", "make", "see", "time", "yeah", "never", "gonna", "wanna",
    "baby", "heart", "night", "feel", "need", "want", "think", "world",
}

ASS_HEADER_TEMPLATE = """[Script Info]
Title: Generated by SyncLingo (Whisper)
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Noto Sans,54,&H00FFFFFF,&H000088EF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2.5,1.0,2,40,40,40,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def get_gpu_hardware_info_fast() -> Tuple[bool, str]:
    """
    Deteksi cepat perangkat GPU tanpa mengimpor PyTorch agar cold-start < 1 detik.
    Menggunakan nvidia-smi jika tersedia.
    """
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=1.5,
                env=clean_external_process_env(),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    return True, f"{parts[0]} ({parts[1]} MiB VRAM)"
                return True, parts[0]
        except Exception:
            pass
    return False, "Mode CPU (deteksi cepat)"


def get_gpu_hardware_info(allow_torch_import: bool = False) -> Tuple[bool, str]:
    """Mengembalikan tuple (cuda_aktif, nama_perangkat) tanpa memuat PyTorch di cold-start."""
    if not allow_torch_import and torch is None:
        return get_gpu_hardware_info_fast()

    torch_module = torch
    if torch_module is None:
        try:
            import torch as imported_torch
            torch_module = imported_torch
        except ImportError:
            return False, "CPU Mode (PyTorch tidak terpasang)"

    try:
        if torch_module.cuda.is_available():
            try:
                props = torch_module.cuda.get_device_properties(0)
                vram_mb = int(props.total_memory / (1024 * 1024))
                return True, f"{props.name} ({vram_mb} MiB VRAM)"
            except Exception:
                return True, torch_module.cuda.get_device_name(0)
    except Exception:
        pass
    return False, "CPU Mode (CUDA tidak aktif)"


def cleanup_gpu_memory() -> None:
    """Membersihkan RAM Python dan cache VRAM PyTorch/CUDA jika PyTorch sudah dimuat."""
    gc.collect()
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass



_WHISPER_LANG_ALIASES = {
    "eng": "en", "english": "en",
    "ind": "id", "bahasa": "id", "indonesian": "id",
    "jpn": "ja", "jap": "ja", "japanese": "ja",
    "kor": "ko", "korean": "ko",
    "zho": "zh", "chi": "zh", "cmn": "zh", "chinese": "zh",
    "yue": "yue", "cantonese": "yue",
    "msa": "ms", "may": "ms", "malay": "ms",
    "spa": "es", "spanish": "es",
    "fra": "fr", "fre": "fr", "french": "fr",
    "deu": "de", "ger": "de", "german": "de",
    "ita": "it", "italian": "it",
    "por": "pt", "portuguese": "pt",
    "rus": "ru", "russian": "ru",
    "tha": "th", "thai": "th",
    "vie": "vi", "vietnamese": "vi",
    "ara": "ar", "arabic": "ar",
    "hin": "hi", "hindi": "hi",
    "tur": "tr", "turkish": "tr",
    "nld": "nl", "dut": "nl", "dutch": "nl",
    "pol": "pl", "polish": "pl",
    "ukr": "uk", "ukrainian": "uk",
    "swe": "sv", "swedish": "sv",
    "nor": "no", "norwegian": "no",
    "dan": "da", "danish": "da",
    "fin": "fi", "finnish": "fi",
    "tgl": "tl", "fil": "tl", "tagalog": "tl",
}

_WHISPER_VALID_LANGS = {
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca",
    "cs", "cy", "da", "de", "el", "en", "es", "et", "eu", "fa", "fi", "fo", "fr",
    "gl", "gu", "ha", "haw", "he", "hi", "hr", "ht", "hu", "hy", "id", "is", "it",
    "ja", "jw", "ka", "kk", "km", "kn", "ko", "la", "lb", "ln", "lo", "lt", "lv",
    "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn", "no",
    "oc", "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn",
    "so", "sq", "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl", "tr",
    "tt", "uk", "ur", "uz", "vi", "yi", "yo", "zh", "yue",
}


def normalize_whisper_lang(code: Optional[str]) -> Optional[str]:
    """Menormalisasi kode bahasa tag (ISO 639-2/3 seperti 'eng', 'ind', 'jpn') ke ISO 639-1 Whisper."""
    if not code:
        return None
    raw = str(code).strip().lower().replace("_", "-")
    if not raw or raw in ("auto", "und", "unknown", "none", "mul", "zxx"):
        return None
    if raw in _WHISPER_VALID_LANGS:
        return raw
    if raw in _WHISPER_LANG_ALIASES:
        return _WHISPER_LANG_ALIASES[raw]
    base = raw.split("-", 1)[0]
    if base in _WHISPER_VALID_LANGS:
        return base
    if base in _WHISPER_LANG_ALIASES:
        return _WHISPER_LANG_ALIASES[base]
    return None


def _segments_to_word_objects(segments: Optional[List[Dict]]) -> List[SimpleNamespace]:
    """
    Membungkus dictionary kata dari _run_transcribe_once() menjadi objek ber-atribut
    .word, .start, .end agar kompatibel dengan pencocokan norm_kata di align_lrc_file().
    Jika daftar words kosong, pecah teks segmen dan interpolasi waktu secara merata.
    """
    result: List[SimpleNamespace] = []
    for seg in segments or []:
        if not isinstance(seg, dict):
            continue
        words = seg.get("words") or []
        if words:
            for w in words:
                if not isinstance(w, dict):
                    continue
                w_text = str(w.get("word", "") or "").strip()
                if not w_text:
                    continue
                try:
                    w_start = float(w.get("start", seg.get("start", 0.0)) or 0.0)
                    w_end = float(w.get("end", w_start + 0.05) or (w_start + 0.05))
                except (TypeError, ValueError):
                    continue
                result.append(
                    SimpleNamespace(
                        word=w_text,
                        start=max(0.0, w_start),
                        end=max(w_start + 0.05, w_end),
                    )
                )
        else:
            raw_text = str(seg.get("text", "") or "").strip()
            tokens = raw_text.split()
            if not tokens:
                continue
            try:
                s_start = max(0.0, float(seg.get("start", 0.0) or 0.0))
                s_end = max(s_start + 0.05, float(seg.get("end", s_start + 0.5) or (s_start + 0.5)))
            except (TypeError, ValueError):
                continue
            step = (s_end - s_start) / len(tokens)
            for idx, tok in enumerate(tokens):
                ws = s_start + idx * step
                we = max(ws + 0.05, ws + step)
                result.append(SimpleNamespace(word=tok, start=ws, end=we))
    return result


def _is_missing_cuda_lib_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        k in msg
        for k in ("libcublas", "libcudnn", "cannot be loaded", "is not found or cannot be loaded")
    )


def _preload_nvidia_cuda_libs() -> None:
    """Memuat libcublas.so.12 / libcudnn.so.9 dari site-packages/nvidia/*/lib jika tersedia."""
    import ctypes
    import glob
    import site

    search_roots = []
    try:
        search_roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        us = site.getusersitepackages()
        if us:
            search_roots.append(us)
    except Exception:
        pass

    lib_dirs = []
    for root in search_roots:
        for p in glob.glob(os.path.join(root, "nvidia", "*", "lib")):
            if os.path.isdir(p) and p not in lib_dirs:
                lib_dirs.append(p)
    if not lib_dirs:
        return

    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    ld_parts = [x for x in current_ld.split(":") if x]
    added = False
    for d in lib_dirs:
        if d not in ld_parts:
            ld_parts.insert(0, d)
            added = True
    if added:
        os.environ["LD_LIBRARY_PATH"] = ":".join(ld_parts)

    for lib_name in ("libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9"):
        for d in lib_dirs:
            candidate = os.path.join(d, lib_name)
            if os.path.isfile(candidate):
                try:
                    ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
                break


def _is_cuda_oom(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cuda oom" in msg
        or exc.__class__.__name__ == "OutOfMemoryError"
    )


def norm_kata(teks: str) -> str:
    return re.sub(r"[^\w']", "", teks).lower()


def find_separated_vocals_track(audio_path: str) -> Optional[str]:
    """
    Mencari trek vokal terpisah (mis. dari Demucs/UVR) di folder yang sama atau subfolder stems/
    untuk diprioritaskan sebelum forced alignment agar instrumen keras tidak menggeser kata.
    """
    if not audio_path:
        return None
    folder = os.path.dirname(os.path.abspath(audio_path))
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    candidates = [
        os.path.join(folder, f"{stem}_vocals.wav"),
        os.path.join(folder, f"{stem}.vocals.wav"),
        os.path.join(folder, f"{stem}_vocals.flac"),
        os.path.join(folder, "stems", stem, "vocals.wav"),
        os.path.join(folder, "separated", "htdemucs", stem, "vocals.wav"),
    ]
    for cand in candidates:
        if os.path.isfile(cand) and os.path.getsize(cand) > 1024:
            return cand
    return None


def compute_safe_median_offset(
    anchor_pairs: List[Tuple[float, float]],
    min_anchors: int = 3,
    min_apply_sec: float = 0.5,
    max_correction_sec: float = 15.0,
) -> float:
    """
    Menghitung median offset (aligned - original) dari anchor berkepercayaan tinggi
    untuk mengoreksi pergeseran konstan (mis. intro panjang video klip) dengan batas aman.
    """
    if len(anchor_pairs) < min_anchors:
        return 0.0
    deltas = sorted(aligned - orig for orig, aligned in anchor_pairs)
    mid = len(deltas) // 2
    median_delta = (deltas[mid] if len(deltas) % 2 == 1 else (deltas[mid - 1] + deltas[mid]) / 2.0)
    # Hanya terapkan jika konsisten (MAD <= 1.5s) dan berada dalam rentang aman
    abs_devs = sorted(abs(d - median_delta) for d in deltas)
    mad = abs_devs[mid] if len(abs_devs) % 2 == 1 else (abs_devs[mid - 1] + abs_devs[mid]) / 2.0
    if mad > 1.5:
        return 0.0
    if abs(median_delta) < min_apply_sec or abs(median_delta) > max_correction_sec:
        return 0.0
    return median_delta


def build_vad_chunks_with_overlap(
    duration_sec: float,
    chunk_sec: float = 25.0,
    overlap_sec: float = 0.75,
) -> List[Tuple[float, float]]:
    """
    Memotong durasi audio/video panjang (1–3 jam) menjadi daftar chunk 20–30 detik
    dengan overlap 0.5–1.0 detik di batas potongan.
    """
    total = max(0.0, float(duration_sec))
    if total <= 0.0:
        return []
    c_len = max(5.0, float(chunk_sec))
    ov = max(0.0, min(c_len * 0.25, float(overlap_sec)))
    if total <= c_len:
        return [(0.0, total)]

    step = c_len - ov
    chunks: List[Tuple[float, float]] = []
    start = 0.0
    while start < total:
        end = min(total, start + c_len)
        chunks.append((round(start, 3), round(end, 3)))
        if end >= total:
            break
        start += step
    return chunks


def merge_overlapping_segments(
    segments: List[Dict],
    overlap_tolerance_sec: float = 1.0,
) -> List[Dict]:
    """
    Menggabungkan kembali segmen dari chunk ber-overlap ke garis waktu absolut
    tanpa duplikasi baris di area overlap.
    """
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: (float(s.get("start", 0.0)), float(s.get("end", 0.0))))
    merged: List[Dict] = []
    for seg in ordered:
        txt = str(seg.get("text", "")).strip()
        norm_txt = " ".join(re.findall(r"[a-zA-Z0-9']+", txt.lower()))
        if not norm_txt:
            continue
        cur_s = float(seg.get("start", 0.0))
        cur_e = float(seg.get("end", cur_s))
        if merged:
            prev = merged[-1]
            prev_txt = " ".join(re.findall(r"[a-zA-Z0-9']+", str(prev.get("text", "")).lower()))
            prev_s = float(prev.get("start", 0.0))
            prev_e = float(prev.get("end", prev_s))
            if norm_txt == prev_txt and abs(cur_s - prev_s) <= overlap_tolerance_sec:
                # Pertahankan segmen berdurasi lebih panjang
                if (cur_e - cur_s) > (prev_e - prev_s):
                    merged[-1] = seg
                continue
            if cur_s < prev_e and norm_txt == prev_txt:
                continue
        merged.append(seg)
    return merged


def run_with_oom_backoff(
    process_batch_fn: Callable[[List, int], List],
    items: List,
    initial_batch_size: int = 8,
    cleanup_fn: Optional[Callable[[], None]] = None,
) -> List:
    """
    Menjalankan pemrosesan batch dengan ukuran batch dinamis:
    saat OutOfMemoryError terjadi, bersihkan cache CUDA, bagi dua batch_size,
    dan ulangi chunk yang gagal tanpa menghentikan seluruh antrean batch.
    """
    if not items:
        return []
    cleanup = cleanup_fn or cleanup_gpu_memory
    batch_size = max(1, int(initial_batch_size))
    results: List = []
    idx = 0
    while idx < len(items):
        batch = items[idx : idx + batch_size]
        try:
            out = process_batch_fn(batch, batch_size)
            results.extend(out)
            idx += len(batch)
        except Exception as exc:
            if not _is_cuda_oom(exc) or batch_size <= 1:
                raise
            cleanup()
            batch_size = max(1, batch_size // 2)
    return results


def enforce_monotonic_timestamp(candidate: float, prev_time: Optional[float], min_step: float = 0.0) -> float:
    """Menjaga timestamp selalu >= 0.0 dan monoton naik terhadap timestamp sebelumnya."""
    val = max(0.0, float(candidate))
    if prev_time is not None:
        val = max(val, float(prev_time) + min_step)
    return val


def filter_hallucinated_segments(
    segments: List[Dict],
    max_consecutive_repeats: int = 4,
) -> Tuple[List[Dict], int]:
    """
    Filter pasca-transkripsi anti-halusinasi:
    membuang segmen yang mengandung pengulangan kata/suku kata identik > 4x beruntun
    atau pengulangan kalimat pendek identik >= 4x berturut-turut dalam durasi singkat.
    """
    cleaned: List[Dict] = []
    dropped = 0
    prev_text_norm = ""
    same_run = 0

    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        is_bad, _ = is_hallucinated_line(text, max_consecutive_repeats=max_consecutive_repeats)
        if is_bad:
            dropped += 1
            continue

        norm = " ".join(re.findall(r"[a-zA-Z0-9']+", text.lower()))
        if norm and norm == prev_text_norm:
            same_run += 1
            if same_run >= 4:
                dropped += 1
                continue
        else:
            prev_text_norm = norm
            same_run = 0

        cleaned.append(seg)
    return cleaned, dropped


def _segment_to_dict(seg: object, offset_sec: float = 0.0) -> Dict:
    if isinstance(seg, dict):
        start = float(seg.get("start", 0.0) or 0.0) + offset_sec
        end = float(seg.get("end", start + 0.5) or (start + 0.5)) + offset_sec
        text = str(seg.get("text", "")).strip()
        raw_words = seg.get("words") or []
    else:
        start = float(getattr(seg, "start", 0.0) or 0.0) + offset_sec
        end = float(getattr(seg, "end", start + 0.5) or (start + 0.5)) + offset_sec
        text = str(getattr(seg, "text", "")).strip()
        raw_words = getattr(seg, "words", None) or []

    words_out: List[Dict] = []
    for w in raw_words:
        if isinstance(w, dict):
            w_text = str(w.get("word", "")).strip()
            w_start = float(w.get("start", start - offset_sec) or 0.0) + offset_sec
            w_end = float(w.get("end", w_start - offset_sec + 0.1) or 0.0) + offset_sec
        else:
            w_text = str(getattr(w, "word", "")).strip()
            w_start = float(getattr(w, "start", start - offset_sec) or 0.0) + offset_sec
            w_end = float(getattr(w, "end", w_start - offset_sec + 0.1) or 0.0) + offset_sec
        if w_text:
            words_out.append({"word": w_text, "start": w_start, "end": max(w_start + 0.05, w_end)})

    return {"start": max(0.0, start), "end": max(start + 0.2, end), "text": text, "words": words_out}


class GPUForcedAligner:
    """Mesin forced alignment & transkripsi otomatis dengan kuantisasi int8_float16 + VAD."""

    CHUNK_DURATION_SEC = 12 * 60  # 12 menit per chunk untuk film/video panjang

    def __init__(
        self,
        translator: MultiProviderTranslator,
        backup_manager: BackupManager,
        log_callback: Optional[Callable[[str], None]] = None,
    ):
        self.translator = translator
        self.backup_manager = backup_manager
        self.log_callback = log_callback
        self._model = None
        self._loaded_model_name = ""
        self._loaded_device = ""
        self._loaded_compute_type = ""
        self._backend = ""  # "faster_whisper" atau "stable_whisper"
        self.drift_threshold = 2.5
        self.lead_in_sec = 0.12  # kompensasi baca awal default 120 ms (tidak pernah < 0.0)
        self.last_error: str = ""
        self.last_status: str = ""
        self.last_audio_error: str = ""
        self.last_align_used_fallback: bool = False
        self.last_align_fallback_reason: str = ""

    def _log(self, msg: str) -> None:
        if self.log_callback:
            self.log_callback(msg)

    def _lazy_import_torch(self) -> None:
        global torch
        if torch is None:
            try:
                import torch as torch_module
                torch = torch_module
            except ImportError:
                torch = None

    def ensure_model_loaded(
        self,
        model_name: str = MODEL_SMALL,
        device: str = "auto",
        compute_type: str = DEFAULT_COMPUTE_TYPE,
        prefer_faster: bool = False,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        """
        Memuat model Whisper secara lazy.
        Untuk transkripsi (prefer_faster=True), memprioritaskan faster-whisper
        dengan kuantisasi int8_float16 yang sangat hemat VRAM di RTX 3050 4 GB.
        """
        global stable_whisper, whisper, faster_whisper_cls
        self._lazy_import_torch()

        target_device = device
        if target_device == "auto":
            if torch is not None:
                target_device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                has_hw_gpu, _ = get_gpu_hardware_info_fast()
                target_device = "cuda" if has_hw_gpu else "cpu"
        elif target_device == "cuda":
            if torch is not None:
                if not torch.cuda.is_available():
                    self._log("[PERINGATAN] CUDA tidak terdeteksi, beralih otomatis ke CPU.")
                    target_device = "cpu"
            else:
                has_hw_gpu, _ = get_gpu_hardware_info_fast()
                if not has_hw_gpu:
                    self._log("[PERINGATAN] CUDA tidak terdeteksi, beralih otomatis ke CPU.")
                    target_device = "cpu"

        # 1. Backend faster-whisper (int8_float16) untuk transkripsi hemat VRAM
        if prefer_faster:
            if faster_whisper_cls is None:
                try:
                    _preload_nvidia_cuda_libs()
                    _patch_pyav_metadata_errors()
                    from faster_whisper import WhisperModel
                    faster_whisper_cls = WhisperModel
                except ImportError:
                    faster_whisper_cls = None
            if faster_whisper_cls is not None:
                actual_ct = compute_type if target_device == "cuda" else "int8"
                if (
                    self._model is not None
                    and self._backend == "faster_whisper"
                    and self._loaded_model_name == model_name
                    and self._loaded_device == target_device
                    and self._loaded_compute_type == actual_ct
                ):
                    return
                self.unload_model()
                self._log(
                    f"[MODEL] Memuat faster-whisper '{model_name}' ({actual_ct}) di {target_device.upper()}..."
                )
                attempts = (
                    [(target_device, actual_ct), (target_device, "float16"), ("cpu", "int8")]
                    if target_device == "cuda" and actual_ct != "float16"
                    else ([(target_device, actual_ct), ("cpu", "int8")] if target_device == "cuda" else [("cpu", "int8")])
                )
                last_fw_exc: Optional[Exception] = None
                for dev_try, ct_try in attempts:
                    if stop_check is not None and stop_check():
                        raise RuntimeError("Dihentikan pengguna sebelum memuat model.")
                    loaded_ok = False
                    # Coba cache lokal dulu agar tidak stall di HuggingFace Hub
                    for local_only in (True, False):
                        if stop_check is not None and stop_check():
                            raise RuntimeError("Dihentikan pengguna sebelum memuat model.")
                        try:
                            if not local_only:
                                self._log(
                                    f"[MODEL] Model '{model_name}' belum ada di cache lokal. Mengunduh dari HF Hub..."
                                )
                            self._model = faster_whisper_cls(
                                model_name,
                                device=dev_try,
                                compute_type=ct_try,
                                local_files_only=local_only,
                            )
                            self._backend = "faster_whisper"
                            self._loaded_model_name = model_name
                            self._loaded_device = dev_try
                            self._loaded_compute_type = ct_try
                            self._log(
                                f"[MODEL] faster-whisper '{model_name}' ({ct_try}) siap di {dev_try.upper()}."
                            )
                            return
                        except TypeError:
                            # Fallback bila mock / versi lama tidak menerima local_files_only
                            self._model = faster_whisper_cls(
                                model_name, device=dev_try, compute_type=ct_try
                            )
                            self._backend = "faster_whisper"
                            self._loaded_model_name = model_name
                            self._loaded_device = dev_try
                            self._loaded_compute_type = ct_try
                            self._log(
                                f"[MODEL] faster-whisper '{model_name}' ({ct_try}) siap di {dev_try.upper()}."
                            )
                            return
                        except Exception as exc:
                            last_fw_exc = exc
                            err_s = str(exc).lower()
                            if local_only and ("not found" in err_s or "cannot find" in err_s or "local" in err_s or "offline" in err_s or "snapshot" in err_s):
                                continue
                            cleanup_gpu_memory()
                            if dev_try == "cuda":
                                self._log(
                                    f"[MODEL] Gagal memuat faster-whisper ({ct_try}) di CUDA ({exc}). Mencoba fallback..."
                                )
                            break
                    if loaded_ok:
                        return
                self._log(f"[MODEL] faster-whisper gagal ({last_fw_exc}), mencoba fallback stable-ts...")

        # 2. Backend stable-ts (diperlukan untuk forced alignment per-kata & fallback transkripsi)
        if stable_whisper is None:
            try:
                import stable_whisper as stable_whisper_module
                import whisper as whisper_module
                stable_whisper = stable_whisper_module
                whisper = whisper_module
            except ImportError:
                stable_whisper = None
                whisper = None
        if stable_whisper is None or torch is None:
            raise RuntimeError(
                "Pustaka 'stable-ts'/'faster-whisper' atau 'torch' belum terpasang di lingkungan Python ini."
            )

        if (
            self._model is not None
            and self._backend == "stable_whisper"
            and self._loaded_model_name == model_name
            and self._loaded_device == target_device
        ):
            return

        self.unload_model()
        self._log(f"[MODEL] Memuat stable-ts '{model_name}' ke perangkat {target_device.upper()}...")
        try:
            self._model = stable_whisper.load_model(model_name, device=target_device)
        except Exception as exc:
            if not (target_device == "cuda" and _is_cuda_oom(exc)):
                raise
            self._log(f"[VRAM] CUDA OOM saat memuat model ({exc}). Beralih ke CPU...")
            cleanup_gpu_memory()
            self._model = stable_whisper.load_model(model_name, device="cpu")
            target_device = "cpu"

        self._backend = "stable_whisper"
        self._loaded_model_name = model_name
        self._loaded_device = target_device
        self._loaded_compute_type = compute_type
        self._log(f"[MODEL] Model '{model_name}' siap di {target_device.upper()}.")

    def unload_model(self) -> None:
        """Membebaskan objek model dari RAM dan VRAM RTX 3050."""
        if self._model is not None:
            model_ref = self._model
            self._model = None
            self._loaded_model_name = ""
            self._loaded_device = ""
            self._loaded_compute_type = ""
            self._backend = ""
            del model_ref
        cleanup_gpu_memory()

    def _inference_ctx(self):
        if torch is not None and hasattr(torch, "inference_mode"):
            return torch.inference_mode()
        if torch is not None and hasattr(torch, "no_grad"):
            return torch.no_grad()
        return nullcontext()

    @staticmethod
    def _ass_timestamp(seconds: float) -> str:
        total_cs = max(0, int(round(seconds * 100)))
        hours, remainder = divmod(total_cs, 360000)
        minutes, remainder = divmod(remainder, 6000)
        secs, centis = divmod(remainder, 100)
        return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"

    @staticmethod
    def _atomic_write_text(target_path: str, content: str) -> None:
        target_dir = os.path.dirname(os.path.abspath(target_path))
        os.makedirs(target_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=target_dir,
            prefix=f".{os.path.basename(target_path)}.",
            suffix=".tmp",
        )
        os.close(fd)
        try:
            with open(tmp_path, "w", encoding="utf-8", newline="") as output:
                output.write(content)
                output.flush()
                os.fsync(output.fileno())
            os.replace(tmp_path, target_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def _format_segments(
        self,
        segments: List[Dict],
        fmt: str,
        metadata: Optional[Dict[str, object]] = None,
        profile: LRCProfile = "bilingual_lengkap",
        keep_closing_blank: bool = False,
        include_closing_word_tag: bool = False,
    ) -> str:
        """Memformat daftar segmen bersih menjadi teks .lrc, .srt, atau .ass."""
        profile = normalisasi_profil_lrc(profile)
        if fmt == "srt":
            blocks: List[str] = []
            for idx, seg in enumerate(segments, 1):
                s_sec, e_sec = clamp_subtitle_duration(seg["start"], seg["end"], 1.0, 6.0)
                text = wrap_subtitle_lines(seg["text"], max_chars=42, max_lines=2)
                if not text:
                    continue
                blocks.append(
                    f"{idx}\n"
                    f"{format_srt_seconds(s_sec)} --> {format_srt_seconds(e_sec)}\n"
                    f"{text}\n"
                )
            return ("\n".join(blocks) + "\n") if blocks else ""

        if fmt == "ass":
            lines: List[str] = []
            for seg in segments:
                s_sec, e_sec = clamp_subtitle_duration(seg["start"], seg["end"], 1.0, 6.0)
                wrapped = wrap_subtitle_lines(seg["text"], max_chars=42, max_lines=2).replace("\n", "\\N")
                if not wrapped:
                    continue
                lines.append(
                    f"Dialogue: 0,{self._ass_timestamp(s_sec)},{self._ass_timestamp(e_sec)},Default,,0,0,0,,{wrapped}\n"
                )
            return (ASS_HEADER_TEMPLATE + "".join(lines)) if lines else ""

        # Format .lrc
        lrc_lines: List[str] = []
        if metadata:
            lrc_lines.extend(
                format_lrc_metadata_headers(
                    title=str(metadata.get("title", "") or ""),
                    artist=str(metadata.get("artist", "") or ""),
                    duration_sec=float(metadata.get("duration_sec", 0.0) or 0.0),
                )
            )
        header_count = len(lrc_lines)
        lrc_lines.append(f"{TAG_MARKER_GPU}\n")
        last_end: Optional[float] = None
        last_written_line_ts: Optional[float] = None
        previous_word_start: Optional[float] = None
        for seg in segments:
            start = seg["start"]
            text = seg["text"].strip()
            if profile == "lrc_standar":
                text = WORD_TS_PATTERN.sub("", text).replace("\u200b", "").strip()
            if not text:
                continue
            words = seg.get("words") or []
            if words:
                parts: List[str] = []
                previous_word_start = None
                last_valid_w_idx = max(
                    (i_w for i_w, w_item in enumerate(words) if str(w_item.get("word", "")).strip()),
                    default=-1,
                )
                for idx_w, w in enumerate(words):
                    w_text = str(w.get("word", "")).strip()
                    w_start = float(w.get("start", start))
                    w_end = float(w.get("end", w_start + 0.1))
                    if w_text:
                        if profile != "lrc_standar":
                            w_start = max(w_start, float(start))
                            if previous_word_start is not None:
                                w_start = max(w_start, previous_word_start + MIN_WORD_GAP_SEC)
                            w_end = max(w_end, w_start + MIN_WORD_GAP_SEC)
                        if idx_w == last_valid_w_idx:
                            if profile == "lrc_standar":
                                parts.append(w_text)
                            elif profile == "karaoke_bersih" and not include_closing_word_tag:
                                parts.append(f"{format_kata_ts(w_start)}{w_text}")
                            else:
                                parts.append(f"{format_kata_ts(w_start)}{w_text}{format_kata_ts(w_end)}")
                            last_end = w_end
                        else:
                            if profile == "lrc_standar":
                                parts.append(w_text)
                            else:
                                parts.append(f"{format_kata_ts(w_start)}{w_text}")
                        previous_word_start = w_start
                if parts:
                    text = " ".join(parts)
            lrc_lines.append(f"{format_baris_ts(start)} {text}\n")
            last_written_line_ts = float(start)
        if len(lrc_lines) <= header_count + 1:
            return ""
        if profile != "lrc_standar" and keep_closing_blank and last_end is not None:
            lrc_lines.append(f"{format_closing_timestamp(last_end + 0.30, last_written_line_ts)}\n")
        lrc_lines = sanitize_lrc_lines(
            lrc_lines,
            profile=profile,
            include_closing_word_tag=(
                True if (profile == "bilingual_lengkap" or include_closing_word_tag) else False
            ),
            keep_closing_blank=keep_closing_blank,
        )
        return "".join(lrc_lines)

    def _load_audio_as_float32(self, media_path: str) -> "Optional[object]":
        """
        Memuat audio 16kHz mono float32 numpy array via WAV sementara (ffmpeg -> wave)
        agar tidak bergantung pada API PyAV yang berubah.
        """
        try:
            import wave
            import numpy as np
        except ImportError:
            return None

        if media_path.lower().endswith(".wav"):
            try:
                with wave.open(media_path, "rb") as wf:
                    if wf.getnchannels() == 1 and wf.getframerate() == 16000 and wf.getsampwidth() == 2:
                        raw = wf.readframes(wf.getnframes())
                        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            except Exception:
                pass

        if not shutil.which("ffmpeg"):
            return None

        tmp_ctx = tempfile.TemporaryDirectory(prefix="synclingo_fw_wav_")
        try:
            tmp_wav = os.path.join(tmp_ctx.name, "audio_16k.wav")
            if self._extract_audio_chunk(media_path, tmp_wav, 0.0, 14400.0, 0):
                with wave.open(tmp_wav, "rb") as wf:
                    raw = wf.readframes(wf.getnframes())
                return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception as exc:
            self.last_audio_error = str(exc)
            self._log(f"[AUDIO] Gagal membaca WAV sementara ({os.path.basename(media_path)}): {exc}")
            return None
        finally:
            tmp_ctx.cleanup()
        self.last_audio_error = "FFmpeg gagal mengekstrak audio menjadi WAV 16 kHz mono"
        return None

    @staticmethod
    def _torch_jit_load_available() -> bool:
        try:
            import torch
            return callable(getattr(getattr(torch, "jit", None), "load", None))
        except Exception:
            return False

    def _run_stable_ts_align(self, audio_input, payload_teks: str, kode_bahasa: Optional[str]):
        """Menjalankan stable-ts align dengan fallback aman jika VAD/Silero/torch.jit.load tidak tersedia."""
        base_kwargs = {
            "language": kode_bahasa,
            "regroup": False,
            "verbose": False,
            "initial_prompt": WHISPER_LYRICS_INITIAL_PROMPT,
        }
        if self._torch_jit_load_available():
            try:
                return self._model.align(
                    audio_input,
                    payload_teks,
                    **base_kwargs,
                    vad=True,
                    suppress_silence=True,
                )
            except (TypeError, AttributeError, ImportError) as exc:
                self._log(f"[INFO] VAD Silero dilewati ({exc}); lanjut dengan suppress_silence=True.")
            except Exception as exc:
                msg = str(exc).lower()
                if any(k in msg for k in ("torch.jit", "silero", "vad", "hub")):
                    self._log(f"[INFO] VAD Silero tidak tersedia ({exc}); lanjut dengan suppress_silence=True.")
                else:
                    raise
        try:
            return self._model.align(
                audio_input,
                payload_teks,
                **base_kwargs,
                suppress_silence=True,
            )
        except TypeError:
            try:
                return self._model.align(
                    audio_input,
                    payload_teks,
                    **base_kwargs,
                )
            except TypeError:
                minimal_kwargs = {k: v for k, v in base_kwargs.items() if k != "initial_prompt"}
                return self._model.align(
                    audio_input,
                    payload_teks,
                    **minimal_kwargs,
                )

    def _load_wav_pcm_float32(self, wav_path: str):
        """Membaca file WAV PCM 16-bit mono 16kHz langsung ke numpy float32 tanpa subprocess ffmpeg."""
        if not wav_path or not wav_path.lower().endswith(".wav") or not os.path.isfile(wav_path):
            return None
        try:
            import wave
            import numpy as np
            with wave.open(wav_path, "rb") as wf:
                if wf.getsampwidth() != 2 or wf.getnchannels() != 1:
                    return None
                raw = wf.readframes(wf.getnframes())
            if not raw:
                return None
            return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception as exc:
            self._log(f"[AUDIO] Fallback baca WAV langsung gagal ({os.path.basename(wav_path)}): {exc}")
            return None

    def _run_transcribe_once(
        self,
        media_path: str,
        language: Optional[str],
        strict_vad: bool,
        offset_sec: float = 0.0,
        vad_enabled: bool = True,
        stop_check: Optional[Callable[[], bool]] = None,
        sensitive_movie_vad: bool = False,
    ) -> List[Dict]:
        """Menjalankan satu kali inferensi transkripsi dengan anti-halusinasi & VAD opsional."""
        language = normalize_whisper_lang(language)
        if self._backend == "faster_whisper":
            if vad_enabled:
                try:
                    from faster_whisper.utils import get_assets_path

                    vad_asset = os.path.join(get_assets_path(), "silero_vad_v6.onnx")
                    if not os.path.isfile(vad_asset):
                        self._log(
                            f"[VAD] Aset Silero tidak ditemukan: {vad_asset}. Melanjutkan transkripsi tanpa VAD."
                        )
                        vad_enabled = False
                except Exception as exc:
                    self._log(f"[VAD] Tidak dapat memverifikasi aset Silero ({exc}). Melanjutkan tanpa VAD.")
                    vad_enabled = False

            fw_kwargs = {
                "language": language,
                "word_timestamps": True,
                "condition_on_previous_text": False,
                "vad_filter": bool(vad_enabled),
                "beam_size": 5,
                "no_speech_threshold": (0.6 if strict_vad else 0.45) if vad_enabled else 0.85,
                "initial_prompt": WHISPER_LYRICS_INITIAL_PROMPT,
            }
            if vad_enabled:
                if sensitive_movie_vad:
                    fw_kwargs["vad_parameters"] = {
                        "threshold": 0.32,
                        "min_speech_duration_ms": 120,
                        "min_silence_duration_ms": 250,
                        "speech_pad_ms": 280,
                    }
                    fw_kwargs["no_speech_threshold"] = 0.35
                elif strict_vad:
                    fw_kwargs["vad_parameters"] = {
                        "threshold": 0.6,
                        "min_speech_duration_ms": 250,
                        "min_silence_duration_ms": 400,
                    }
                else:
                    fw_kwargs["vad_parameters"] = {
                        "threshold": 0.45,
                        "min_speech_duration_ms": 150,
                        "min_silence_duration_ms": 300,
                    }
            _patch_pyav_metadata_errors()
            fw_input = self._load_audio_as_float32(media_path)
            if fw_input is None:
                if self.last_audio_error:
                    raise RuntimeError(
                        f"{self.last_audio_error}: {os.path.basename(media_path)}"
                    )
                self._log(
                    f"[AUDIO] Fallback ke jalur decoder bawaan untuk {os.path.basename(media_path)}"
                )
                fw_input = media_path
            seg_gen, _info = self._model.transcribe(fw_input, **fw_kwargs)
            results: List[Dict] = []
            try:
                for s in seg_gen:
                    if stop_check is not None and stop_check():
                        break
                    results.append(_segment_to_dict(s, offset_sec=offset_sec))
            finally:
                try:
                    del fw_input
                except Exception:
                    pass
                gc.collect()
            return results

        # stable-ts backend: decode ke float32 numpy array 16kHz mono via ffmpeg ber-env bersih
        # agar stable-ts / whisper tidak memanggil ffmpeg internal dengan LD_LIBRARY_PATH bundel
        tmp_wav_ctx = None
        src_for_st = self._load_audio_as_float32(media_path)
        if src_for_st is None:
            if self.last_audio_error:
                raise RuntimeError(
                    f"{self.last_audio_error}: {os.path.basename(media_path)}"
                )
            src_for_st = media_path
            if not media_path.lower().endswith(".wav") and shutil.which("ffmpeg"):
                tmp_wav_ctx = tempfile.TemporaryDirectory(prefix="synclingo_st_wav_")
                wav_candidate = os.path.join(tmp_wav_ctx.name, "input_16k.wav")
                if self._extract_audio_chunk(media_path, wav_candidate, 0.0, 14400.0, 0):
                    src_for_st = wav_candidate
            if isinstance(src_for_st, str) and src_for_st.lower().endswith(".wav"):
                pcm_arr = self._load_wav_pcm_float32(src_for_st)
                if pcm_arr is not None:
                    src_for_st = pcm_arr
        try:
            kwargs = {
                "language": language,
                "verbose": False,
                "word_timestamps": True,
                "condition_on_previous_text": False,
                "no_speech_threshold": (0.6 if strict_vad else 0.45) if vad_enabled else 0.85,
            }
            try:
                with self._inference_ctx():
                    if vad_enabled:
                        result = self._model.transcribe(src_for_st, vad=True, **kwargs)
                    else:
                        result = self._model.transcribe(src_for_st, vad=False, **kwargs)
            except TypeError:
                with self._inference_ctx():
                    result = self._model.transcribe(src_for_st, **kwargs)
        finally:
            if tmp_wav_ctx is not None:
                tmp_wav_ctx.cleanup()
        raw_segs = list(getattr(result, "segments", []) or [])
        if not raw_segs and isinstance(result, dict):
            raw_segs = list(result.get("segments", []) or [])
        out = [_segment_to_dict(s, offset_sec=offset_sec) for s in raw_segs]
        del raw_segs, result
        return out

    def _extract_audio_chunk(
        self,
        media_path: str,
        chunk_wav: str,
        start_sec: float,
        duration_sec: float,
        audio_track_index: int = 0,
    ) -> bool:
        """Mengekstrak potongan audio 16kHz mono WAV via ffmpeg untuk menghemat RAM."""
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return False
        cmd = build_ffmpeg_audio_extract_cmd(
            ffmpeg_path=ffmpeg,
            media_path=media_path,
            output_wav=chunk_wav,
            start_sec=start_sec,
            duration_sec=duration_sec,
            audio_track_index=audio_track_index,
        )
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120,
                env=clean_external_process_env(),
            )
            ok = proc.returncode == 0 and os.path.exists(chunk_wav) and os.path.getsize(chunk_wav) > 0
            if not ok:
                stderr = (proc.stderr or "").strip()
                self.last_audio_error = (
                    f"FFmpeg gagal membaca '{os.path.basename(media_path)}'"
                    + (f": {stderr}" if stderr else "")
                )
                self._log(f"[FFmpeg] {self.last_audio_error}")
            return ok
        except subprocess.TimeoutExpired:
            self.last_audio_error = f"FFmpeg timeout saat membaca '{os.path.basename(media_path)}'"
            self._log(f"[FFmpeg] {self.last_audio_error}")
            return False
        except Exception as exc:
            self.last_audio_error = f"FFmpeg error saat membaca '{os.path.basename(media_path)}': {exc}"
            self._log(f"[FFmpeg] {self.last_audio_error}")
            return False

    def transcribe_media(
        self,
        media_path: str,
        base_folder: str,
        model_name: str = MODEL_SMALL,
        device: str = "auto",
        compute_type: str = DEFAULT_COMPUTE_TYPE,
        strict_vad: bool = False,
        source_lang: str = "auto",
        output_format: str = "lrc",
        output_path: Optional[str] = None,
        audio_track_index: int = 0,
        create_backup: bool = True,
        backup_manager: Optional[BackupManager] = None,
        stop_check: Optional[Callable[[], bool]] = None,
        resume_partial: bool = True,
        chunk_progress_callback: Optional[Callable[[int, int, float], None]] = None,
        vad_enabled: bool = True,
        profile: LRCProfile = "bilingual_lengkap",
        keep_closing_blank: bool = False,
    ) -> Optional[str]:
        """
        Mentranskripsi audio/video menjadi .lrc, .srt, atau .ass dengan:
        - kuantisasi int8_float16
        - condition_on_previous_text=False + VAD
        - filter anti-halusinasi pasca-transkripsi
        - pemrosesan bertahap per chunk 12 menit untuk film panjang
        """
        profile = normalisasi_profil_lrc(profile)
        self.last_error = ""
        self.last_status = ""
        if not media_path or not os.path.isfile(media_path):
            self.last_error = f"File media tidak ditemukan: {media_path}"
            self._log(f"[LEWATI - MEDIA TIDAK ADA] {media_path}")
            return None
        if stop_check and stop_check():
            return None

        fmt = output_format.lower().lstrip(".")
        if fmt not in ("lrc", "srt", "ass"):
            fmt = "lrc"

        target_path = output_path or (os.path.splitext(media_path)[0] + f".{fmt}")
        active_backup = backup_manager or self.backup_manager
        t0 = time.time()
        nama_media = os.path.basename(media_path)
        meta_info = extract_media_metadata_fallback(media_path)
        meta_lang = str(meta_info.get("language", "") or "").strip().lower()
        clean_src = (source_lang or "auto").strip().lower()
        if clean_src and clean_src != "auto":
            language = clean_src
        elif meta_lang and len(meta_lang) in (2, 3):
            language = meta_lang
        else:
            language = None  # auto-detect oleh Whisper bila metadata bahasa kosong

        self._log(
            f"[WHISPER] Transkripsi {nama_media} -> .{fmt} (model={model_name}, {compute_type}, vad={'ketat' if strict_vad else 'normal'})..."
        )

        all_segments: List[Dict] = []
        dropped = 0
        did_relaxed_retry = False
        try:
            if stop_check is not None and stop_check():
                return None
            self.ensure_model_loaded(
                model_name=model_name,
                device=device,
                compute_type=compute_type,
                prefer_faster=True,
                stop_check=stop_check,
            )

            # Cek durasi video untuk menentukan chunking bertahap
            duration_sec = 0.0
            if shutil.which("ffprobe"):
                info = probe_media_streams(media_path, timeout=6.0)
                duration_sec = float(info.get("duration", 0.0) or 0.0)

            use_chunking = fmt in ("srt", "ass") and duration_sec > self.CHUNK_DURATION_SEC and bool(shutil.which("ffmpeg"))

            if use_chunking:
                total_chunks = int(math.ceil(duration_sec / self.CHUNK_DURATION_SEC))
                part_file = target_path + ".part"
                meta_file = target_path + ".part.meta.json"
                start_chunk = 0
                if resume_partial and os.path.exists(part_file) and os.path.exists(meta_file):
                    try:
                        with open(meta_file, "r", encoding="utf-8") as mf:
                            meta_saved = json.load(mf)
                        saved_chunks = int(meta_saved.get("completed_chunks", 0) or 0)
                        if (
                            0 < saved_chunks < total_chunks
                            and int(meta_saved.get("total_chunks", 0) or 0) == total_chunks
                            and int(meta_saved.get("audio_track_index", 0) or 0) == audio_track_index
                        ):
                            saved_segs = meta_saved.get("segments") or []
                            if isinstance(saved_segs, list) and saved_segs:
                                all_segments.extend(saved_segs)
                                start_chunk = saved_chunks
                                self._log(
                                    f"[RESUME] Melanjutkan {nama_media} dari chunk {start_chunk + 1}/{total_chunks} ({len(all_segments)} segmen tersimpan)."
                                )
                    except Exception:
                        start_chunk = 0

                self._log(
                    f"[CHUNK] Video berdurasi {duration_sec/60:.1f} menit -> diproses dalam {total_chunks} chunk (12 mnt/chunk)."
                )
                chunk_times: List[float] = []
                with tempfile.TemporaryDirectory(prefix="synclingo_chunk_") as tmp_dir:
                    for c_idx in range(start_chunk, total_chunks):
                        c_t0 = time.time()
                        if stop_check and stop_check():
                            self._log(f"[HENTI AMAN] Dihentikan pada chunk {c_idx + 1}/{total_chunks}. Progres disimpan untuk auto-resume.")
                            break
                        offset = c_idx * self.CHUNK_DURATION_SEC
                        chunk_wav = os.path.join(tmp_dir, f"chunk_{c_idx}.wav")
                        self._log(f"[CHUNK] Mengekstrak & transkripsi chunk {c_idx + 1}/{total_chunks}...")
                        ok = self._extract_audio_chunk(
                            media_path, chunk_wav, offset, self.CHUNK_DURATION_SEC, audio_track_index
                        )
                        if not ok:
                            continue
                        try:
                            chunk_segs = self._run_transcribe_once(chunk_wav, language, strict_vad, offset_sec=offset, vad_enabled=vad_enabled, stop_check=stop_check, sensitive_movie_vad=(fmt in ("srt", "ass")))
                        except Exception as exc:
                            if self._backend == "faster_whisper" and _is_missing_cuda_lib_error(exc):
                                self._log(
                                    f"[CUDA LIB] {exc}. Beralih otomatis ke faster-whisper CPU (int8)..."
                                )
                                self.unload_model()
                                self.ensure_model_loaded(
                                    model_name=model_name,
                                    device="cpu",
                                    prefer_faster=True,
                                    stop_check=stop_check,
                                )
                                chunk_segs = self._run_transcribe_once(
                                    chunk_wav,
                                    language,
                                    strict_vad,
                                    offset_sec=offset,
                                    vad_enabled=vad_enabled,
                                    stop_check=stop_check,
                                )
                            elif self._loaded_device == "cuda" and _is_cuda_oom(exc):
                                self._log(f"[VRAM] CUDA OOM di chunk {c_idx + 1}. Fallback ke CPU...")
                                self.unload_model()
                                self.ensure_model_loaded(model_name=model_name, device="cpu", prefer_faster=True)
                                chunk_segs = self._run_transcribe_once(chunk_wav, language, strict_vad, offset_sec=offset, vad_enabled=vad_enabled, stop_check=stop_check, sensitive_movie_vad=(fmt in ("srt", "ass")))
                            else:
                                raise
                        clean_chunk, dropped_c = filter_hallucinated_segments(chunk_segs)
                        if not clean_chunk and strict_vad:
                            self._log(
                                f"[VAD RETRY] Chunk {c_idx + 1} kosong dengan VAD ketat. Mengulang 1x dengan VAD lebih longgar..."
                            )
                            retry_segs = self._run_transcribe_once(
                                chunk_wav,
                                language,
                                False,
                                offset_sec=offset,
                                vad_enabled=vad_enabled,
                                stop_check=stop_check,
                                sensitive_movie_vad=(fmt in ("srt", "ass")),
                            )
                            clean_chunk, dropped_r = filter_hallucinated_segments(retry_segs)
                            dropped_c += dropped_r
                            del retry_segs
                        if dropped_c:
                            self._log(f"[ANTI-HALUSINASI] Membuang {dropped_c} baris berulang di chunk {c_idx + 1}.")
                        all_segments.extend(clean_chunk)
                        # Simpan progres sementara + sidecar metadata untuk auto-resume
                        partial_text = self._format_segments(
                            all_segments,
                            fmt,
                            metadata=meta_info if fmt == 'lrc' else None,
                            profile=profile,
                            keep_closing_blank=keep_closing_blank,
                        )
                        if partial_text:
                            self._atomic_write_text(part_file, partial_text)
                            try:
                                self._atomic_write_text(
                                    meta_file,
                                    json.dumps(
                                        {
                                            "completed_chunks": c_idx + 1,
                                            "total_chunks": total_chunks,
                                            "audio_track_index": audio_track_index,
                                            "model_name": model_name,
                                            "segments": all_segments,
                                        },
                                        ensure_ascii=False,
                                    ),
                                )
                            except Exception:
                                pass
                        chunk_times.append(time.time() - c_t0)
                        if chunk_progress_callback is not None:
                            avg_c = sum(chunk_times) / max(1, len(chunk_times))
                            eta_sec = avg_c * max(0, total_chunks - (c_idx + 1))
                            chunk_progress_callback(c_idx + 1, total_chunks, eta_sec)
                        del chunk_segs, clean_chunk
                        cleanup_gpu_memory()
            else:
                # Untuk file pendek atau lagu: jika ada audio track selain 0 pada video, ekstrak dulu
                src_input = media_path
                tmp_wav_ctx = None
                try:
                    if fmt in ("srt", "ass") and audio_track_index > 0 and shutil.which("ffmpeg"):
                        tmp_wav_ctx = tempfile.TemporaryDirectory(prefix="synclingo_atrk_")
                        tmp_wav = os.path.join(tmp_wav_ctx.name, "track.wav")
                        if self._extract_audio_chunk(media_path, tmp_wav, 0.0, max(duration_sec, 7200.0), audio_track_index):
                            src_input = tmp_wav

                    try:
                        raw_segs = self._run_transcribe_once(
                            src_input,
                            language,
                            strict_vad,
                            vad_enabled=vad_enabled,
                            stop_check=stop_check,
                            sensitive_movie_vad=(fmt in ("srt", "ass")),
                        )
                    except Exception as exc:
                        if self._backend == "faster_whisper" and _is_missing_cuda_lib_error(exc):
                            self._log(
                                f"[CUDA LIB] {exc}. Beralih otomatis ke faster-whisper CPU..."
                            )
                            self.unload_model()
                            self.ensure_model_loaded(
                                model_name=model_name,
                                device="cpu",
                                prefer_faster=True,
                                stop_check=stop_check,
                            )
                            raw_segs = self._run_transcribe_once(
                                src_input,
                                language,
                                strict_vad,
                                vad_enabled=vad_enabled,
                                stop_check=stop_check,
                                sensitive_movie_vad=(fmt in ("srt", "ass")),
                            )
                        elif self._loaded_device == "cuda" and _is_cuda_oom(exc):
                            self._log(f"[VRAM] CUDA OOM saat transkripsi ({exc}). Mengulang di CPU...")
                            self.unload_model()
                            self.ensure_model_loaded(model_name=model_name, device="cpu", prefer_faster=True)
                            if stop_check is not None and stop_check():
                                return None
                            raw_segs = self._run_transcribe_once(
                                src_input,
                                language,
                                strict_vad,
                                vad_enabled=vad_enabled,
                                stop_check=stop_check,
                                sensitive_movie_vad=(fmt in ("srt", "ass")),
                            )
                        else:
                            raise
                finally:
                    if tmp_wav_ctx is not None:
                        tmp_wav_ctx.cleanup()

                all_segments, dropped = filter_hallucinated_segments(raw_segs)
                did_relaxed_retry = False
                if not all_segments and vad_enabled and strict_vad:
                    did_relaxed_retry = True
                    self._log(
                        f"[VAD RETRY] Output kosong dengan VAD ketat pada {nama_media}. Mengulang 1x dengan VAD lebih longgar..."
                    )
                    retry_input = media_path
                    retry_tmp = None
                    try:
                        if fmt in ("srt", "ass") and audio_track_index > 0 and shutil.which("ffmpeg"):
                            retry_tmp = tempfile.TemporaryDirectory(prefix="synclingo_atrk_r_")
                            r_wav = os.path.join(retry_tmp.name, "track.wav")
                            if self._extract_audio_chunk(media_path, r_wav, 0.0, max(duration_sec, 7200.0), audio_track_index):
                                retry_input = r_wav
                        if stop_check is not None and stop_check():
                            return None
                        retry_segs = self._run_transcribe_once(
                            retry_input,
                            language,
                            False,
                            vad_enabled=vad_enabled,
                            stop_check=stop_check,
                            sensitive_movie_vad=(fmt in ("srt", "ass")),
                        )
                    finally:
                        if retry_tmp is not None:
                            retry_tmp.cleanup()
                    all_segments, dropped_r = filter_hallucinated_segments(retry_segs)
                    dropped += dropped_r
                    del retry_segs
                if dropped:
                    self._log(f"[ANTI-HALUSINASI] Membuang {dropped} baris halusinasi berulang pada {nama_media}.")
                del raw_segs

            if not all_segments:
                if stop_check is not None and stop_check():
                    return None
                dropped_any = dropped
                did_retry = did_relaxed_retry
                has_valid_duration = duration_sec > 0.0
                if dropped_any == 0 and has_valid_duration and ((vad_enabled and did_retry) or (not vad_enabled)):
                    self.last_status = "Instrumental"
                    self.last_error = (
                        "Tidak ada vokal terdeteksi setelah 2 lapis pengecekan VAD"
                        if vad_enabled
                        else "Tidak ada vokal terdeteksi (VAD nonaktif)"
                    )
                    self._log(f"[INSTRUMENTAL] {nama_media}: {self.last_error}")
                    return None

                if dropped_any:
                    self.last_error = f"Seluruh {dropped_any} segmen terdeteksi halusinasi berulang"
                elif strict_vad and vad_enabled:
                    self.last_error = "Transkripsi kosong (0 baris valid) setelah 1x retry VAD longgar"
                else:
                    self.last_error = "Transkripsi kosong (tidak ada suara valid terdeteksi)"
                self._log(f"[GAGAL - KOSONG] {nama_media}: {self.last_error}")
                return None

            # Isi length dari segmen terakhir jika metadata duration_sec kosong
            if fmt == "lrc" and not float(meta_info.get("duration_sec", 0.0) or 0.0) and all_segments:
                meta_info["duration_sec"] = float(all_segments[-1].get("end", 0.0) or 0.0)

            content = self._format_segments(
                all_segments,
                fmt,
                metadata=meta_info if fmt == "lrc" else None,
                profile=profile,
                keep_closing_blank=keep_closing_blank,
            )
            if not content:
                self.last_error = "Gagal memformat segmen transkripsi menjadi file output"
                self._log(f"[GAGAL - FORMAT] {nama_media}: {self.last_error}")
                return None

            if os.path.exists(target_path) and create_backup and active_backup is not None:
                active_backup.ensure_backup(target_path, base_folder)
                self._log(f"[BACKUP] File lama dicadangkan: {os.path.basename(target_path)}")

            self._atomic_write_text(target_path, content)
            for tmp_sidecar in (target_path + ".part", target_path + ".part.meta.json"):
                if os.path.exists(tmp_sidecar):
                    try:
                        os.remove(tmp_sidecar)
                    except OSError:
                        pass

            durasi = time.time() - t0
            self._log(f"[WHISPER OK] {os.path.basename(target_path)} selesai ({durasi:.1f} dtk).")
            return target_path
        finally:
            all_segments.clear()
            del all_segments
            cleanup_gpu_memory()

    def align_embedded_lyrics(
        self,
        media_path: str,
        embedded_text: str,
        base_folder: str,
        model_name: str = MODEL_SMALL,
        device: str = "auto",
        source_lang: str = "auto",
        target_lang: str = "id",
        enable_bilingual: bool = True,
        create_backup: bool = True,
        stop_check: Optional[Callable[[], bool]] = None,
        profile: LRCProfile = "bilingual_lengkap",
        keep_closing_blank: bool = False,
    ) -> Optional[str]:
        """
        Memprioritaskan lirik tertanam (embedded lyrics) untuk langsung melakukan
        forced alignment timestamp sebelum menjalankan transkripsi penuh dari nol.
        """
        profile = normalisasi_profil_lrc(profile)
        lines = [ln.strip() for ln in embedded_text.splitlines() if ln.strip()]
        if not lines:
            return None
        target_lrc = os.path.splitext(media_path)[0] + ".lrc"
        # Jika lirik tertanam sudah memiliki timestamp [mm:ss.xx], tulis langsung lalu align
        has_ts = any(LINE_PATTERN.match(ln) for ln in lines)
        if has_ts:
            payload = [ln + "\n" for ln in lines]
        else:
            payload = [f"[00:00.00] {ln}\n" for ln in lines]

        if os.path.exists(target_lrc) and create_backup:
            self.backup_manager.ensure_backup(target_lrc, base_folder)

        self._atomic_write_text(target_lrc, "".join(payload))
        self._log(f"[EMBEDDED] Memakai lirik tertanam untuk forced alignment: {os.path.basename(media_path)}")
        res = self.align_lrc_file(
            lrc_path=target_lrc,
            base_folder=base_folder,
            model_name=model_name,
            device=device,
            source_lang=source_lang,
            target_lang=target_lang,
            enable_bilingual=enable_bilingual,
            force=True,
            create_backup=False,
            profile=profile,
            keep_closing_blank=keep_closing_blank,
            stop_check=stop_check,
        )
        return target_lrc if res == "OK" else None

    def deteksi_bahasa_lirik(self, teks_list: List[str], audio_path: Optional[str] = None) -> str:
        gabungan = "\n".join(teks_list)
        if re.search(r"[\u3040-\u309f\u30a0-\u30ff]", gabungan):
            return "ja"
        if re.search(r"[\uac00-\ud7af\u1100-\u11ff]", gabungan):
            return "ko"
        if re.search(r"[\u4e00-\u9fff]", gabungan):
            return "zh"
        if re.search(r"[\u0400-\u04ff]", gabungan):
            return "ru"
        if re.search(r"[\u0600-\u06ff]", gabungan):
            return "ar"
        if re.search(r"[\u0e00-\u0e7f]", gabungan):
            return "th"

        kata_list = re.findall(r"[a-zA-ZÀ-ÿ']+", gabungan.lower())
        total_kata = max(1, len(kata_list))
        skor_id = sum(1 for k in kata_list if k in KATA_KHAS_ID)
        skor_en = sum(1 for k in kata_list if k in KATA_KHAS_EN)

        if skor_id >= 4 and skor_id > skor_en * 2 and (skor_id / total_kata) >= 0.15:
            return "id"
        if skor_en >= 5 and skor_en > skor_id * 2 and (skor_en / total_kata) >= 0.20:
            return "en"

        if (
            self._backend == "stable_whisper"
            and self._model is not None
            and whisper is not None
            and audio_path
        ):
            mel = None
            audio = None
            tmp_det_ctx = None
            try:
                # Ekstrak potongan 30 dtk ke WAV sementara agar bebas dari ffmpeg stdout Broken pipe
                if shutil.which("ffmpeg"):
                    import wave
                    import numpy as np
                    tmp_det_ctx = tempfile.TemporaryDirectory(prefix="synclingo_lang_")
                    det_wav = os.path.join(tmp_det_ctx.name, "sample.wav")
                    dur = 0.0
                    if shutil.which("ffprobe"):
                        dur = float(probe_media_streams(audio_path, timeout=5.0).get("duration", 0.0) or 0.0)
                    sample_starts = [0.0]
                    if dur > 90.0:
                        sample_starts = [max(0.0, dur * 0.15), max(0.0, dur * 0.50), max(0.0, dur * 0.78)]
                    elif dur > 55.0:
                        sample_starts = [20.0, max(0.0, dur * 0.55)]
                    agg_probs: Dict[str, float] = {}
                    for s_idx, start_s in enumerate(sample_starts):
                        seg_wav = os.path.join(tmp_det_ctx.name, f"sample_{s_idx}.wav")
                        if not self._extract_audio_chunk(audio_path, seg_wav, start_s, 25.0, 0):
                            continue
                        with wave.open(seg_wav, "rb") as wf:
                            raw_pcm = wf.readframes(wf.getnframes())
                        seg_audio = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
                        if seg_audio.size < 16000:
                            continue
                        seg_energy = float(np.sqrt(np.mean(seg_audio ** 2)))
                        weight = max(0.1, seg_energy)
                        seg_pad = whisper.pad_or_trim(seg_audio)
                        mel = whisper.log_mel_spectrogram(
                            seg_pad, n_mels=self._model.dims.n_mels
                        ).to(self._model.device)
                        with self._inference_ctx():
                            _, probs = self._model.detect_language(mel)
                        for lang_code, prob in (probs or {}).items():
                            agg_probs[lang_code] = agg_probs.get(lang_code, 0.0) + float(prob) * weight
                    if agg_probs:
                        bahasa_terdeteksi = max(agg_probs, key=agg_probs.get)
                        if bahasa_terdeteksi:
                            return bahasa_terdeteksi
                if audio is None:
                    audio = self._load_audio_as_float32(audio_path)
                if audio is not None:
                    if len(audio) > 16000 * 60:
                        mulai = len(audio) // 3
                        audio = audio[mulai : mulai + 16000 * 30]
                    audio = whisper.pad_or_trim(audio)
                    mel = whisper.log_mel_spectrogram(
                        audio, n_mels=self._model.dims.n_mels
                    ).to(self._model.device)
                    with self._inference_ctx():
                        _, probs = self._model.detect_language(mel)
                    bahasa_terdeteksi = max(probs, key=probs.get)
                    if bahasa_terdeteksi:
                        return bahasa_terdeteksi
            except Exception:
                pass
            finally:
                if tmp_det_ctx is not None:
                    tmp_det_ctx.cleanup()
                if mel is not None:
                    del mel
                if audio is not None:
                    del audio
                cleanup_gpu_memory()

        return "id" if skor_id > skor_en else "en"

    def _baca_file_lrc(self, path: str):
        with open(path, "rb") as f:
            mentah = f.read()
        enc = "utf-8-sig" if mentah.startswith(b"\xef\xbb\xbf") else "utf-8"
        lines = decode_text_bytes(mentah).splitlines()

        sudah_whisper = any(line.strip().lower() == TAG_MARKER_GPU for line in lines)
        meta_header: List[str] = []
        kelompok_ts: Dict[str, List[str]] = {}
        urutan_ts: List[str] = []

        offset_ms = parse_lrc_offset_ms(lines)
        for line in lines:
            clean = line.strip()
            if clean.lower() == TAG_MARKER_GPU:
                continue
            m = LINE_PATTERN.match(clean)
            if not m:
                if clean.startswith("[") and not SINGLE_TS_PATTERN.match(clean):
                    if not OFFSET_TAG_PATTERN.match(clean):
                        meta_header.append(clean)
                continue

            semua_ts = SINGLE_TS_PATTERN.findall(m.group(1))
            teks_mentah = VOCAL_PREFIX_PATTERN.sub("", m.group(2).strip()).strip()
            teks_bersih = WORD_TS_PATTERN.sub("", teks_mentah).replace("\u200b", "").strip()

            for mm, ss, xx in semua_ts:
                ts_raw = f"[{mm}:{ss}.{xx}]"
                t_raw = parse_detik(ts_raw)
                if t_raw is not None and offset_ms != 0:
                    ts_str = format_baris_ts(apply_lrc_offset(t_raw, offset_ms))
                else:
                    ts_str = ts_raw
                if ts_str not in kelompok_ts:
                    kelompok_ts[ts_str] = []
                    urutan_ts.append(ts_str)
                kelompok_ts[ts_str].append(teks_bersih)

        entri: List[Tuple[Optional[float], str, str, str]] = []
        for ts_str in urutan_ts:
            daftar_baris = [b for b in kelompok_ts[ts_str] if b]
            t_detik = parse_detik(ts_str)
            if not daftar_baris:
                entri.append((t_detik, ts_str, "", ""))
                continue

            asli = daftar_baris[0]
            terjemahan = ""
            if len(daftar_baris) > 1:
                terjemahan = daftar_baris[1]
            elif asli in self.translator.cache:
                terjemahan = self.translator.cache[asli]

            entri.append((t_detik, ts_str, asli, terjemahan))

        entri.sort(key=lambda x: (x[0] is None, x[0] if x[0] is not None else 0.0))
        return meta_header, entri, enc, sudah_whisper

    def _ekstrak_struktur_beranchor(self, lrc_path: str, base_folder: str):
        meta_cur, entri_cur, enc_cur, sudah_whisper = self._baca_file_lrc(lrc_path)
        peta_terj_cur = {asli: terj for _, _, asli, terj in entri_cur if asli and terj}

        backup_path = self.backup_manager.get_backup_path(lrc_path, base_folder)
        if os.path.exists(backup_path):
            meta_bak, entri_bak, enc_bak, _ = self._baca_file_lrc(backup_path)
            entri_gabung = []
            for t_detik, ts_str, asli, terj_bak in entri_bak:
                terj = (
                    peta_terj_cur.get(asli)
                    or terj_bak
                    or self.translator.cache.get(asli, "")
                )
                entri_gabung.append((t_detik, ts_str, asli, terj))
            return meta_bak, entri_gabung, enc_bak, sudah_whisper

        return meta_cur, entri_cur, enc_cur, sudah_whisper

    def align_lrc_file(
        self,
        lrc_path: str,
        base_folder: str,
        model_name: str = MODEL_SMALL,
        device: str = "auto",
        source_lang: str = "auto",
        target_lang: str = "id",
        enable_bilingual: bool = True,
        target_only: bool = False,
        force: bool = False,
        repair_only: bool = False,
        create_backup: bool = True,
        stop_check: Optional[Callable[[], bool]] = None,
        profile: LRCProfile = "bilingual_lengkap",
        keep_closing_blank: bool = False,
        include_closing_word_tag: bool = False,
    ) -> str:
        """
        Menyelaraskan waktu per kata pada file .lrc menggunakan stable-ts GPU.
        Mengembalikan status singkat: 'OK', 'SKIPPED', atau 'FAILED'.
        """
        profile = normalisasi_profil_lrc(profile)
        nama = os.path.basename(lrc_path)
        audio_path = cari_audio_pendamping(lrc_path)
        if not audio_path:
            self._log(f"[LEWATI - AUDIO TIDAK ADA] {nama}")
            return "SKIPPED"

        backup_path = self.backup_manager.get_backup_path(lrc_path, base_folder)
        alasan_repair = ""
        if repair_only and not force:
            perlu, alasan_repair = cek_drift_lrc(lrc_path, backup_path)
            if not perlu:
                self._log(f"[LEWATI - SUDAH AKURAT] {nama}")
                return "SKIPPED"

        meta_header, entri, enc, sudah_whisper = self._ekstrak_struktur_beranchor(
            lrc_path, base_folder
        )
        if sudah_whisper and not force and not repair_only:
            self._log(f"[LEWATI - SUDAH GPU ALIGN] {nama}")
            return "SKIPPED"

        entri = deduplicate_and_merge_entries(entri)
        indeks_berisi: List[int] = []
        teks_untuk_align: List[str] = []
        baris_beranchor: List[str] = []
        peta_backing_vocal: Dict[int, List[Tuple[int, str]]] = {}
        t_sebelumnya = -1.0
        semua_punya_ts = True

        for i, (t_detik, _, asli, _) in enumerate(entri):
            if asli and asli.lower() not in SKIP_WORDS and re.search(r"\w", asli):
                main_text, backing_parts = strip_backing_vocals(asli)
                indeks_berisi.append(i)
                teks_untuk_align.append(main_text)
                if backing_parts:
                    peta_backing_vocal[i] = backing_parts
                if t_detik is not None:
                    t_anchor = max(t_detik, t_sebelumnya + 0.02)
                    t_sebelumnya = t_anchor
                    baris_beranchor.append(f"{format_baris_ts(t_anchor)} {main_text}")
                else:
                    semua_punya_ts = False

        if not teks_untuk_align:
            self._log(f"[LEWATI - TANPA TEKS] {nama}")
            return "SKIPPED"
        idx_terakhir_berisi = indeks_berisi[-1]

        try:
            self.ensure_model_loaded(
                model_name=model_name,
                device=device,
                prefer_faster=False,
                stop_check=stop_check,
            )
        except (RuntimeError, ImportError) as exc:
            err_low = str(exc).lower()
            if not any(k in err_low for k in ("stable-ts", "stable_whisper", "torch")):
                raise
            self._log(
                "[ALIGN FALLBACK] stable-ts/torch tidak tersedia, menyelaraskan menggunakan faster-whisper (word_timestamps=True)..."
            )
            self.ensure_model_loaded(
                model_name=model_name,
                device=device,
                prefer_faster=True,
                stop_check=stop_check,
            )

        kode_bahasa = (
            source_lang.strip().lower()
            if source_lang and source_lang.strip().lower() != "auto"
            else self.deteksi_bahasa_lirik(teks_untuk_align, audio_path)
        )

        peta_terj_baru: Dict[int, str] = {}
        if enable_bilingual:
            belum_terj = [
                (idx_e, entri[idx_e][2])
                for idx_e in indeks_berisi
                if not entri[idx_e][3]
            ]
            if belum_terj:
                song_title = ""
                song_artist = ""
                for _mh in meta_header:
                    _ml = _mh.strip()
                    if _ml.lower().startswith("[ti:") and _ml.endswith("]"):
                        song_title = _ml[4:-1].strip()
                    elif _ml.lower().startswith("[ar:") and _ml.endswith("]"):
                        song_artist = _ml[4:-1].strip()
                song_ctx = {
                    "title": song_title,
                    "artist": song_artist,
                    "full_lyrics": "\n".join(entri[idx_e][2] for idx_e in indeks_berisi),
                }
                try:
                    hasil_terj = self.translator.translate_many(
                        [t for _, t in belum_terj],
                        sumber=kode_bahasa,
                        target_lang=target_lang,
                        stop_check=stop_check,
                        song_context=song_ctx,
                    )
                except TypeError:
                    hasil_terj = self.translator.translate_many(
                        [t for _, t in belum_terj],
                        sumber=kode_bahasa,
                        target_lang=target_lang,
                        stop_check=stop_check,
                    )
                if len(hasil_terj) == len(belum_terj):
                    for (idx_e, _), terj in zip(belum_terj, hasil_terj):
                        peta_terj_baru[idx_e] = terj

        label_mode = f"REPAIR: {alasan_repair}" if alasan_repair else "GPU ALIGN"
        t0 = time.time()
        hasil_align = None
        segmen_list = None
        semua_kata_audio = None

        try:
            payload_teks = (
                "\n".join(baris_beranchor)
                if semua_punya_ts and len(baris_beranchor) == len(teks_untuk_align)
                else "\n".join(teks_untuk_align)
            )

            vocals_path = find_separated_vocals_track(audio_path)
            if vocals_path:
                self._log(f"[VOCAL STEM] Menggunakan trek vokal terpisah: {os.path.basename(vocals_path)}")
            align_source = vocals_path or audio_path
            self.last_audio_error = ""
            with tempfile.TemporaryDirectory(prefix="synclingo_align_") as _align_tmp_dir:
                temp_wav = os.path.join(_align_tmp_dir, "align_input.wav")
                extracted_ok = self._extract_audio_chunk(align_source, temp_wav, 0.0, 0.0)
                if extracted_ok and os.path.isfile(temp_wav):
                    align_input = temp_wav
                elif self.last_audio_error:
                    raise RuntimeError(
                        f"{self.last_audio_error}: {os.path.basename(audio_path)}"
                    )
                else:
                    align_input = align_source
                if self._backend == "faster_whisper":
                    try:
                        fw_segs = self._run_transcribe_once(
                            align_input,
                            kode_bahasa,
                            strict_vad=False,
                            vad_enabled=True,
                            stop_check=stop_check,
                        )
                    except Exception as exc:
                        if _is_missing_cuda_lib_error(exc) or (
                            self._loaded_device == "cuda" and _is_cuda_oom(exc)
                        ):
                            self._log(
                                f"[ALIGN FALLBACK] {exc}. Mengulang faster-whisper di CPU (int8)..."
                            )
                            self.unload_model()
                            self.ensure_model_loaded(
                                model_name=model_name,
                                device="cpu",
                                prefer_faster=True,
                                stop_check=stop_check,
                            )
                            fw_segs = self._run_transcribe_once(
                                align_input,
                                kode_bahasa,
                                strict_vad=False,
                                vad_enabled=True,
                                stop_check=stop_check,
                            )
                        else:
                            raise
                    fw_words = _segments_to_word_objects(fw_segs)
                    hasil_align = SimpleNamespace(
                        segments=[],
                        all_words=lambda _words=fw_words: _words,
                    )
                else:
                    # Muat WAV PCM langsung ke numpy float32 agar stable-ts tidak memanggil ffmpeg
                    # dengan LD_LIBRARY_PATH PyInstaller (penyebab error "FFmpeg failed to read").
                    st_align_audio = align_input
                    if isinstance(align_input, str) and align_input.lower().endswith(".wav"):
                        pcm_arr = self._load_wav_pcm_float32(align_input)
                        if pcm_arr is not None:
                            st_align_audio = pcm_arr
                    try:
                        with self._inference_ctx():
                            hasil_align = self._run_stable_ts_align(
                                st_align_audio,
                                payload_teks,
                                kode_bahasa,
                            )
                    except Exception as exc:
                        if not (self._loaded_device == "cuda" and _is_cuda_oom(exc)):
                            raise
                        self._log(f"[VRAM] CUDA OOM saat align ({exc}). Mengulang di CPU...")
                        self.unload_model()
                        self.ensure_model_loaded(model_name=model_name, device="cpu", prefer_faster=False)
                        with self._inference_ctx():
                            hasil_align = self._run_stable_ts_align(
                                st_align_audio,
                                payload_teks,
                                kode_bahasa,
                            )

            if stop_check and stop_check():
                self._log(f"[HENTI AMAN] {nama} dibatalkan sebelum penulisan.")
                return "SKIPPED"

            self.last_align_used_fallback = False
            self.last_align_fallback_reason = ""

            peta_baris_kata: Dict[int, List[Tuple[Optional[float], Optional[float], str]]] = {}
            segmen_list = list(hasil_align.segments)

            if len(segmen_list) == len(indeks_berisi):
                for idx_entri, seg, teks_baris in zip(indeks_berisi, segmen_list, teks_untuk_align):
                    kata_asli_list = teks_baris.split()
                    kata_seg = list(seg.words)
                    hasil_kata_baris, _ = match_line_words(
                        kata_asli_list, kata_seg, 0, lead_in_sec=self.lead_in_sec, norm_fn=norm_kata, consume_on_miss=True
                    )
                    peta_baris_kata[idx_entri] = hasil_kata_baris
            else:
                semua_kata_audio = hasil_align.all_words()
                ptr = 0
                for idx_entri, teks_baris in zip(indeks_berisi, teks_untuk_align):
                    kata_asli_list = teks_baris.split()
                    hasil_kata_baris, ptr = match_line_words(
                        kata_asli_list, semua_kata_audio, ptr, lead_in_sec=self.lead_in_sec, norm_fn=norm_kata, consume_on_miss=False
                    )
                    peta_baris_kata[idx_entri] = hasil_kata_baris

            baru_isi: List[str] = []
            waktu_selesai_terakhir: Optional[float] = None
            aligned_lines_count = 0
            fallback_lines_count = 0
            low_cov_count = 0
            drift_count = 0
            kecepatan_fallback = hitung_kecepatan_vokal(
                [(t, teks) for t, _, teks, _ in entri if teks]
            )

            anchor_pairs: List[Tuple[float, float]] = []
            for i_a, (t_orig_a, _ts_a, _asli_a, _terj_a) in enumerate(entri):
                if t_orig_a is None or i_a not in peta_baris_kata:
                    continue
                valid_a = [w[0] for w in peta_baris_kata[i_a] if w[0] is not None]
                if valid_a:
                    anchor_pairs.append((t_orig_a, valid_a[0]))
            median_intro_offset = compute_safe_median_offset(anchor_pairs)
            if median_intro_offset != 0.0:
                self._log(
                    f"[OFFSET] Koreksi median offset konstan terdeteksi: {median_intro_offset:+.2f} dtk"
                )
            prev_line_ts: Optional[float] = None

            for i, (t_orig, ts_orig, asli, terj_lama) in enumerate(entri):
                terjemahan = peta_terj_baru.get(i, terj_lama)
                if i not in peta_baris_kata:
                    if profile in ("lrc_standar", "karaoke_bersih"):
                        asli = WORD_TS_PATTERN.sub("", asli).replace("\u200b", "").strip()
                    baru_isi.append(f"{ts_orig} {asli}\n" if asli else f"{ts_orig}\n")
                    continue

                daftar_kata = peta_baris_kata[i]
                waktu_valid = [w[0] for w in daftar_kata if w[0] is not None]
                valid_ratio = (len(waktu_valid) / len(daftar_kata)) if daftar_kata else 0.0
                t_baris = waktu_valid[0] if waktu_valid else (t_orig or 0.0)
                t_orig_adj = (
                    max(0.0, t_orig + median_intro_offset) if t_orig is not None else None
                )
                if prev_line_ts is not None and t_baris < prev_line_ts:
                    t_baris = enforce_monotonic_timestamp(t_baris, prev_line_ts, min_step=0.0)

                low_coverage_fallback = valid_ratio < 0.5 and t_orig is not None
                drift_fallback = (
                    t_orig_adj is not None and abs(t_baris - t_orig_adj) > self.drift_threshold
                )
                if low_coverage_fallback or drift_fallback:
                    fallback_lines_count += 1
                    if low_coverage_fallback:
                        low_cov_count += 1
                    if drift_fallback:
                        drift_count += 1
                    t_fallback = t_orig if t_orig is not None else t_baris
                    if prev_line_ts is not None and t_fallback < prev_line_ts:
                        t_fallback = enforce_monotonic_timestamp(t_fallback, prev_line_ts, min_step=0.0)
                    t_next_orig: Optional[float] = None
                    for j in range(i + 1, len(entri)):
                        kandidat = entri[j][0]
                        if kandidat is not None and kandidat > t_fallback:
                            t_next_orig = kandidat
                            break
                    teks_fallback = sisipkan_timestamp_kata(
                        asli,
                        t_fallback,
                        t_next_orig,
                        kecepatan_vokal=kecepatan_fallback,
                        is_baris_terakhir=(i == idx_terakhir_berisi),
                        paksa_hitung_ulang=True,
                        profile=profile,
                        include_closing_word_tag=include_closing_word_tag,
                    )
                    ts_fallback = format_baris_ts(t_fallback)
                    prev_line_ts = t_fallback
                    baru_isi.append(f"{ts_fallback} {teks_fallback}\n")
                    if enable_bilingual and terjemahan:
                        baru_isi.append(
                            f"{ts_fallback} {format_baris_terjemahan(terjemahan, t_fallback, profile)}\n"
                        )
                    continue

                t_baris, daftar_kata = trim_intro_stretch_and_word_duration(
                    daftar_kata, t_baris, prev_line_ts, max_word_dur=1.2
                )
                if i in peta_backing_vocal:
                    _next_ts_cand = None
                    for _j in range(i + 1, len(entri)):
                        if entri[_j][0] is not None and entri[_j][0] > t_baris:
                            _next_ts_cand = entri[_j][0]
                            break
                    daftar_kata = reinsert_backing_vocals(
                        daftar_kata, peta_backing_vocal[i], t_baris, next_line_ts=_next_ts_cand
                    )
                aligned_lines_count += 1
                ts_baris = format_baris_ts(t_baris)
                potongan: List[str] = []
                previous_word_start: Optional[float] = None
                for idx_k, (w_start, w_end, k_teks) in enumerate(daftar_kata):
                    if w_start is None:
                        if profile == "lrc_standar":
                            potongan.append(k_teks)
                            continue
                        w_start = max(
                            t_baris,
                            (previous_word_start + MIN_WORD_GAP_SEC) if previous_word_start is not None else t_baris,
                        )
                        w_end = w_start + 0.15
                    w_start = max(w_start, t_baris)
                    if profile != "lrc_standar" and previous_word_start is not None:
                        w_start = max(w_start, previous_word_start + MIN_WORD_GAP_SEC)
                    if idx_k == len(daftar_kata) - 1 and w_end is not None:
                        if profile != "lrc_standar":
                            w_end = max(w_end, w_start + MIN_WORD_GAP_SEC)
                        if profile == "lrc_standar":
                            potongan.append(k_teks)
                        elif profile == "karaoke_bersih" and not include_closing_word_tag:
                            potongan.append(f"{format_kata_ts(w_start)}{k_teks}")
                        else:
                            potongan.append(f"{format_kata_ts(w_start)}{k_teks}{format_kata_ts(w_end)}")
                        waktu_selesai_terakhir = w_end
                    else:
                        if profile == "lrc_standar":
                            potongan.append(k_teks)
                        else:
                            potongan.append(f"{format_kata_ts(w_start)}{k_teks}")
                    previous_word_start = w_start

                prev_line_ts = t_baris
                if target_only and terjemahan:
                    baru_isi.append(f"{ts_baris} {terjemahan}\n")
                else:
                    baru_isi.append(f"{ts_baris} {' '.join(potongan)}\n")
                    if enable_bilingual and terjemahan:
                        baru_isi.append(
                            f"{ts_baris} {format_baris_terjemahan(terjemahan, t_baris, profile)}\n"
                        )

            baru = [m + "\n" for m in meta_header]
            if aligned_lines_count > 0 and aligned_lines_count >= fallback_lines_count:
                baru.append(f"{TAG_MARKER_GPU}\n")
            if fallback_lines_count > aligned_lines_count or aligned_lines_count == 0:
                total_checked = aligned_lines_count + fallback_lines_count
                self.last_align_used_fallback = True
                self.last_align_fallback_reason = (
                    f"Fallback {fallback_lines_count}/{total_checked} baris "
                    f"(cov={low_cov_count}, drift={drift_count}, off={median_intro_offset:+.2f}s)"
                )
            baru.extend(baru_isi)

            if (
                profile != "lrc_standar"
                and keep_closing_blank
                and waktu_selesai_terakhir is not None
            ):
                previous_line = parse_detik(format_baris_ts(max(0.0, waktu_selesai_terakhir - 0.30)))
                baru.append(
                    f"{format_closing_timestamp(waktu_selesai_terakhir + 0.30, previous_line)}\n"
                )

            baru = sanitize_lrc_lines(
                baru,
                profile=profile,
                include_closing_word_tag=(
                    True if (profile == "bilingual_lengkap" or include_closing_word_tag) else False
                ),
                keep_closing_blank=keep_closing_blank,
            )

            self.backup_manager.atomic_write_lines(
                lrc_path,
                baru,
                encoding="utf-8",
                base_folder=base_folder,
                create_backup=create_backup,
            )
            durasi_proses = time.time() - t0
            self._log(f"[{label_mode}] {nama} ({kode_bahasa})... OK ({durasi_proses:.1f} dtk)")
            return "OK"
        finally:
            if semua_kata_audio is not None:
                del semua_kata_audio
            if segmen_list is not None:
                del segmen_list
            if hasil_align is not None:
                del hasil_align
            cleanup_gpu_memory()
