from pathlib import Path
import sys
import unicodedata

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.gpu_aligner import (
    build_vad_chunks_with_overlap,
    merge_overlapping_segments,
    run_with_oom_backoff,
)
from core.library_index import (
    load_file_overrides,
    save_file_override,
    validate_output_file_on_disk,
)
from core.lrc_engine import (
    LyricLine,
    LyricWord,
    compute_actual_chars_per_sec,
    export_universal_lrc,
)
from core.online_lyrics import clean_title_text, normalize_unicode_nfc


def test_universal_lrc_offset_baking_and_zero_header():
    lines = [
        LyricLine(
            start=10.0,
            words=[
                LyricWord("Hello", 10.0, 11.0),
                LyricWord("world", 11.0, 12.0),
            ],
        ),
        LyricLine(
            start=13.0,
            words=[
                LyricWord("Second", 13.0, 14.0),
                LyricWord("line", 14.0, 15.0),
            ],
        ),
    ]
    out = export_universal_lrc(lines, profile="universal", offset_ms=500, emit_zero_offset_header=True)
    assert "[offset:0]" in out
    assert "[00:09.50] Hello world" in out
    assert "[00:12.50] Second line" in out
    assert "<" not in out
    assert "\r" not in out


def test_enhanced_karaoke_no_trailing_empty_tag_by_default():
    lines = [
        LyricLine(
            start=10.0,
            words=[
                LyricWord("One", 10.0, 10.8),
                LyricWord("two", 10.8, 12.0),
            ],
        )
    ]
    out_default = export_universal_lrc(lines, profile="enhanced_karaoke")
    assert "<00:10.00>One" in out_default
    assert "<00:10.80>two" in out_default
    assert not out_default.strip().endswith(">")

    out_closing = export_universal_lrc(
        lines, profile="enhanced_karaoke", include_closing_word_tag=True
    )
    assert out_closing.strip().endswith("<00:12.00>")


def test_universal_lrc_clamps_negative_offset_and_keeps_monotonic():
    lines = [
        LyricLine(start=0.2, words=[LyricWord("Start", 0.2, 1.0)]),
        LyricLine(start=0.1, words=[LyricWord("Out", 0.1, 1.0), LyricWord("of", 1.0, 1.2), LyricWord("order", 1.2, 1.5)]),
    ]
    out = export_universal_lrc(lines, profile="universal", offset_ms=-1000)
    assert "[00:01.10] Out of order" in out
    assert "[00:01.20] Start" in out


def test_vad_chunks_with_overlap_and_dedup_merge():
    chunks = build_vad_chunks_with_overlap(duration_sec=65.0, chunk_sec=25.0, overlap_sec=1.0)
    assert len(chunks) >= 3
    assert chunks[0][0] == 0.0
    assert chunks[-1][1] == 65.0
    assert chunks[1][0] < chunks[0][1]

    segs = [
        {"start": 0.0, "end": 5.0, "text": "Line A"},
        {"start": 24.5, "end": 25.0, "text": "Overlap line"},
        {"start": 24.6, "end": 25.2, "text": "Overlap line"},
        {"start": 26.0, "end": 30.0, "text": "Line B"},
    ]
    merged = merge_overlapping_segments(segs, overlap_tolerance_sec=0.5)
    texts = [s["text"] for s in merged]
    assert texts == ["Line A", "Overlap line", "Line B"]


def test_run_with_oom_backoff_halves_batch_size():
    items = list(range(10))
    seen_batches = []
    cleanups = []

    def fn(batch, batch_size):
        seen_batches.append(batch_size)
        if batch_size > 2:
            raise RuntimeError("CUDA out of memory")
        return [x * 2 for x in batch]

    res = run_with_oom_backoff(
        fn, items, initial_batch_size=8, cleanup_fn=lambda: cleanups.append(1)
    )
    assert res == [x * 2 for x in items]
    assert 8 in seen_batches
    assert 4 in seen_batches
    assert 2 in seen_batches
    assert len(cleanups) >= 2


def test_validate_output_file_on_disk_consistent_before_and_after_reload(tmp_path):
    good = tmp_path / "good.lrc"
    good.write_text("[00:01.00] Hello\n[00:05.00] World\n", encoding="utf-8")
    r1 = validate_output_file_on_disk(str(good), media_duration_sec=10.0)
    r2 = validate_output_file_on_disk(str(good), media_duration_sec=10.0)
    assert r1 == r2
    assert r1["hallucination"] == "0"

    hallu = tmp_path / "hallu.lrc"
    hallu.write_text(
        "".join(f"[00:{i:02d}.00] Same repeat line\n" for i in range(1, 8)),
        encoding="utf-8",
    )
    rh = validate_output_file_on_disk(str(hallu), media_duration_sec=60.0)
    assert rh["hallucination"] == "1"
    assert rh["status"] == "Perlu Cek"

    overflow = tmp_path / "overflow.lrc"
    overflow.write_text("[00:01.00] Hello\n[05:30.00] Way past end\n", encoding="utf-8")
    ro = validate_output_file_on_disk(str(overflow), media_duration_sec=60.0)
    assert ro["status"] == "Perlu Cek"
    assert ro["valid"] == "0"
    assert "melebihi durasi media" in ro["repair_reason"]


def test_compute_actual_chars_per_sec_no_16_clamp():
    slow = compute_actual_chars_per_sec([(0.0, "1234567890"), (5.0, "end")])
    assert slow is not None
    assert slow < 10.0
    assert compute_actual_chars_per_sec([]) is None


def test_persistent_file_overrides(tmp_path):
    ov_path = str(tmp_path / "file_overrides.json")
    save_file_override(
        "123:180000:abc",
        forced_language="ja",
        manual_lyric_candidate="Yoasobi Idol",
        output_profile="enhanced_karaoke",
        path=ov_path,
    )
    loaded = load_file_overrides(ov_path)
    assert loaded["123:180000:abc"]["forced_language"] == "ja"
    assert loaded["123:180000:abc"]["manual_lyric_candidate"] == "Yoasobi Idol"
    assert loaded["123:180000:abc"]["output_profile"] == "enhanced_karaoke"


def test_unicode_nfc_normalization():
    nfd = unicodedata.normalize("NFD", "ガチ恋")
    assert normalize_unicode_nfc(nfd) == unicodedata.normalize("NFC", "ガチ恋")
    assert clean_title_text(nfd) == unicodedata.normalize("NFC", "ガチ恋")


def test_gpu_format_segments_karaoke_closing_word_tag(tmp_path):
    from unittest.mock import MagicMock
    from core.backup_manager import BackupManager
    from core.gpu_aligner import GPUForcedAligner

    aligner = GPUForcedAligner(MagicMock(), BackupManager(str(tmp_path / ".backup")), lambda _: None)
    segments = [{
        "start": 10.0,
        "end": 12.0,
        "text": "One two",
        "words": [
            {"word": "One", "start": 10.0, "end": 10.5},
            {"word": "two", "start": 10.5, "end": 12.0},
        ],
    }]
    out_default = aligner._format_segments(
        segments, "lrc", profile="karaoke_bersih", keep_closing_blank=False
    )
    line_default = [ln for ln in out_default.splitlines() if ln.startswith("[00:10.00]")][0]
    assert not line_default.endswith(">")

    out_closed = aligner._format_segments(
        segments,
        "lrc",
        profile="karaoke_bersih",
        keep_closing_blank=False,
        include_closing_word_tag=True,
    )
    line_closed = [ln for ln in out_closed.splitlines() if ln.startswith("[00:10.00]")][0]
    assert line_closed.endswith(">")
