from pathlib import Path
from unittest.mock import MagicMock
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.backup_manager import BackupManager
from core.gpu_aligner import GPUForcedAligner
from core.gpu_aligner import clean_external_process_env as clean_gpu_env
from core.lrc_engine import (
    format_baris_terjemahan,
    normalisasi_profil_lrc,
    sisipkan_timestamp_kata,
    sudah_bilingual,
)


def test_old_profile_names_remain_backward_compatible_aliases():
    assert normalisasi_profil_lrc("fooyin") == "bilingual_lengkap"
    assert normalisasi_profil_lrc("standard") == "lrc_standar"
    assert normalisasi_profil_lrc("karaoke_clean") == "karaoke_bersih"
    assert normalisasi_profil_lrc("universal") == "lrc_standar"
    assert normalisasi_profil_lrc("enhanced_karaoke") == "karaoke_bersih"


def test_external_ffmpeg_does_not_inherit_bundled_library_path(monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/synclingo/_internal")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/local/lib")
    env = clean_gpu_env()
    assert env["LD_LIBRARY_PATH"] == "/usr/local/lib"


def test_bilingual_detection_accepts_0_01_offset_in_all_profiles():
    lines = [
        "[01:20.00] Original line",
        "[01:20.01] (Terjemahan)",
    ]
    assert sudah_bilingual(lines)
    for _profile in ("bilingual_lengkap", "lrc_standar", "karaoke_bersih"):
        assert sudah_bilingual(lines)


def test_bilingual_detection_keeps_duplicate_timestamp_legacy():
    lines = [
        "[01:20.00] Original",
        "[01:20.00] (Translation)",
    ] * 4
    assert sudah_bilingual(lines)


def test_word_timestamp_profiles():
    bilingual_lengkap = sisipkan_timestamp_kata("One two", 10.0, 12.0, profile="bilingual_lengkap")
    assert bilingual_lengkap.startswith("<00:10.00>")
    assert "<00:" in bilingual_lengkap
    assert "\u200b" not in bilingual_lengkap
    assert bilingual_lengkap.endswith(">")

    bilingual_no_closing = sisipkan_timestamp_kata(
        "One two", 10.0, 12.0, profile="bilingual_lengkap", include_closing_word_tag=False
    )
    assert not bilingual_no_closing.endswith(">")

    lrc_standar = sisipkan_timestamp_kata("One two", 10.0, 12.0, profile="lrc_standar")
    assert lrc_standar == "One two"

    karaoke = sisipkan_timestamp_kata("One two", 10.0, 12.0, profile="karaoke_bersih")
    assert "\u200b" not in karaoke
    assert "<" in karaoke
    assert karaoke.startswith("<00:10.00>")
    assert not karaoke.endswith(">")


def test_translation_format_profiles():
    bilingual_lengkap = format_baris_terjemahan("Hello", 10.0, "bilingual_lengkap")
    assert "\u200b" not in bilingual_lengkap
    assert bilingual_lengkap == "(Hello)"

    lrc_standar = format_baris_terjemahan("Hello", 10.0, "lrc_standar")
    karaoke = format_baris_terjemahan("Hello", 10.0, "karaoke_bersih")
    assert lrc_standar == "(Hello)"
    assert karaoke == "(Hello)"


def test_gpu_segment_profiles_have_no_forbidden_tags(tmp_path):
    aligner = GPUForcedAligner(MagicMock(), BackupManager(str(tmp_path / ".backup")), lambda _: None)
    segments = [{
        "start": 10.0,
        "end": 12.0,
        "text": "One two",
        "words": [
            {"word": "One", "start": 10.0, "end": 10.01},
            {"word": "two", "start": 10.01, "end": 12.0},
        ],
    }]

    standard = aligner._format_segments(
        segments, "lrc", profile="lrc_standar", keep_closing_blank=False
    )
    assert "<" not in standard
    assert "\u200b" not in standard
    assert not any(line.endswith(" ") for line in standard.splitlines() if line.startswith("["))

    karaoke = aligner._format_segments(
        segments, "lrc", profile="karaoke_bersih", keep_closing_blank=True
    )
    assert "\u200b" not in karaoke
    assert "<" in karaoke
    assert "[00:12.30]\n" in karaoke
    assert "[00:12.30] " not in karaoke
