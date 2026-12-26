"""
Diagnostik cepat (Quick Doctor) untuk memeriksa kesiapan runtime SyncLingo:
- ketersediaan ffmpeg & ffprobe
- perangkat keras GPU / CUDA & status torch
- backend alignment aktif (stable-ts+torch vs faster-whisper mode --slim)
- status kunci API OpenSubtitles (bila fitur subtitle online aktif)
- izin tulis folder konfigurasi/cache
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import Callable, List, Optional


@dataclass(frozen=True)
class DoctorCheck:
    key: str
    label_key: str
    status: str  # "ok" | "warn" | "error"
    detail: str


def run_quick_doctor(
    *,
    opensubtitles_enabled: bool = False,
    opensubtitles_api_key: str = "",
    online_lyrics_enabled: bool = False,
    config_dir: Optional[str] = None,
    which_fn: Callable[[str], Optional[str]] = shutil.which,
) -> List[DoctorCheck]:
    """Menjalankan pemeriksaan lingkungan ringan tanpa operasi jaringan yang memblokir UI."""
    checks: List[DoctorCheck] = []

    # 1. ffmpeg & ffprobe
    ffmpeg_path = which_fn("ffmpeg")
    ffprobe_path = which_fn("ffprobe")
    if ffmpeg_path and ffprobe_path:
        checks.append(DoctorCheck("ffmpeg", "doc_chk_ffmpeg", "ok", "ffmpeg & ffprobe tersedia"))
    elif ffmpeg_path or ffprobe_path:
        missing = "ffprobe" if not ffprobe_path else "ffmpeg"
        checks.append(
            DoctorCheck("ffmpeg", "doc_chk_ffmpeg", "warn", f"{missing} tidak ditemukan di PATH")
        )
    else:
        checks.append(
            DoctorCheck(
                "ffmpeg",
                "doc_chk_ffmpeg",
                "error",
                "ffmpeg & ffprobe tidak ditemukan; ekstraksi audio/softsub tidak akan berjalan",
            )
        )

    # 2. GPU / CUDA & torch
    has_torch = False
    cuda_available = False
    try:
        import torch  # type: ignore

        has_torch = True
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        has_torch = False

    has_hw_gpu = False
    gpu_name = ""
    try:
        from .gpu_aligner import get_gpu_hardware_info_fast

        has_hw_gpu, gpu_name = get_gpu_hardware_info_fast()
    except Exception:
        pass

    if cuda_available:
        checks.append(
            DoctorCheck("gpu", "doc_chk_gpu", "ok", gpu_name or "CUDA aktif melalui PyTorch")
        )
    elif has_hw_gpu:
        checks.append(
            DoctorCheck(
                "gpu",
                "doc_chk_gpu",
                "warn",
                f"{gpu_name or 'GPU NVIDIA'} terdeteksi (mode ramping/tanpa torch CUDA; faster-whisper tetap jalan)",
            )
        )
    else:
        checks.append(
            DoctorCheck("gpu", "doc_chk_gpu", "warn", "GPU CUDA tidak terdeteksi — akan memakai CPU")
        )

    # 3. Backend alignment & transkripsi
    has_faster = False
    has_stable = False
    try:
        import faster_whisper  # type: ignore  # noqa: F401

        has_faster = True
    except Exception:
        pass
    try:
        import stable_whisper  # type: ignore  # noqa: F401

        has_stable = True
    except Exception:
        pass

    if has_stable and has_torch and has_faster:
        checks.append(
            DoctorCheck(
                "backend",
                "doc_chk_backend",
                "ok",
                "Lengkap: faster-whisper + stable-ts + torch",
            )
        )
    elif has_faster:
        checks.append(
            DoctorCheck(
                "backend",
                "doc_chk_backend",
                "warn",
                "Mode Ramping (--slim): align & transkripsi memakai faster-whisper (word_timestamps=True)",
            )
        )
    elif has_stable and has_torch:
        checks.append(
            DoctorCheck(
                "backend",
                "doc_chk_backend",
                "ok",
                "stable-ts + torch tersedia (tanpa faster-whisper)",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                "backend",
                "doc_chk_backend",
                "error",
                "Tidak ada backend Whisper yang terpasang (faster-whisper / stable-ts)",
            )
        )

    # 4. LRCLIB online lyrics
    checks.append(
        DoctorCheck(
            "lrclib",
            "doc_chk_lrclib",
            "ok" if online_lyrics_enabled else "warn",
            "Aktif (gratis tanpa API key)" if online_lyrics_enabled else "Nonaktif (offline)",
        )
    )

    # 5. OpenSubtitles API key
    has_os_key = bool((opensubtitles_api_key or "").strip())
    if opensubtitles_enabled and not has_os_key:
        checks.append(
            DoctorCheck(
                "opensubtitles",
                "doc_chk_opensubtitles",
                "warn",
                "Aktif tetapi API key kosong — isi di Pengaturan agar pencarian berjalan",
            )
        )
    elif opensubtitles_enabled and has_os_key:
        checks.append(
            DoctorCheck("opensubtitles", "doc_chk_opensubtitles", "ok", "Aktif (API key terisi)")
        )
    else:
        checks.append(
            DoctorCheck("opensubtitles", "doc_chk_opensubtitles", "ok", "Nonaktif (offline)")
        )

    # 6. Izin tulis direktori konfigurasi/cache
    cfg_dir = config_dir or os.path.join(os.path.expanduser("~"), ".config", "synclingo")
    try:
        os.makedirs(cfg_dir, exist_ok=True)
        probe_path = os.path.join(cfg_dir, ".write_test")
        with open(probe_path, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe_path)
        checks.append(DoctorCheck("config", "doc_chk_config", "ok", cfg_dir))
    except OSError as exc:
        checks.append(
            DoctorCheck("config", "doc_chk_config", "error", f"Tidak bisa menulis ke {cfg_dir}: {exc}")
        )

    return checks
