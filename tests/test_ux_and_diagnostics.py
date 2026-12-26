from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.diagnostics import run_quick_doctor
from core.word_matcher import match_line_words
from ui import i18n


def test_quick_doctor_reports_missing_ffmpeg_and_os_key(tmp_path):
    checks = run_quick_doctor(
        opensubtitles_enabled=True,
        opensubtitles_api_key="",
        online_lyrics_enabled=True,
        config_dir=str(tmp_path / "cfg"),
        which_fn=lambda _name: None,
    )
    by_key = {c.key: c for c in checks}
    assert by_key["ffmpeg"].status == "error"
    assert by_key["opensubtitles"].status == "warn"
    assert by_key["lrclib"].status == "ok"
    assert by_key["config"].status == "ok"


def test_quick_doctor_all_ok_ffmpeg_and_os_key(tmp_path):
    checks = run_quick_doctor(
        opensubtitles_enabled=True,
        opensubtitles_api_key="my-free-key",
        online_lyrics_enabled=True,
        config_dir=str(tmp_path / "cfg"),
        which_fn=lambda name: f"/usr/bin/{name}",
    )
    by_key = {c.key: c for c in checks}
    assert by_key["ffmpeg"].status == "ok"
    assert by_key["opensubtitles"].status == "ok"


def test_match_line_words_no_consume_on_miss_preserves_pointer():
    pool = [
        SimpleNamespace(word="Hello", start=1.0, end=1.4),
        SimpleNamespace(word="world", start=1.5, end=1.9),
    ]
    matched, ptr = match_line_words(
        ["Missing", "Word"],
        pool,
        0,
        lead_in_sec=0.0,
        norm_fn=lambda s: s.lower(),
        consume_on_miss=False,
    )
    assert ptr == 0
    assert all(w[0] is None for w in matched)

    matched2, ptr2 = match_line_words(
        ["Hello", "world"],
        pool,
        ptr,
        lead_in_sec=0.1,
        norm_fn=lambda s: s.lower(),
        consume_on_miss=False,
    )
    assert ptr2 == 2
    assert abs(matched2[0][0] - 0.9) < 1e-6
    assert abs(matched2[1][0] - 1.4) < 1e-6


def test_align_lrc_sets_fallback_flag_when_majority_lines_fallback(tmp_path, monkeypatch):
    import core.gpu_aligner as ga_mod
    from core.backup_manager import BackupManager

    audio = tmp_path / "fb.flac"
    audio.write_bytes(b"fake")
    lrc = tmp_path / "fb.lrc"
    lrc.write_text(
        "[00:05.00] First line\n"
        "[00:10.00] Second missing\n"
        "[00:15.00] Third missing\n",
        encoding="utf-8",
    )
    aligner = ga_mod.GPUForcedAligner(
        translator=MagicMock(),
        backup_manager=BackupManager(str(tmp_path / ".backup")),
        log_callback=lambda _m: None,
    )
    aligner.ensure_model_loaded = MagicMock()
    aligner.deteksi_bahasa_lirik = MagicMock(return_value="en")
    aligner._backend = "stable_whisper"
    aligner._loaded_device = "cpu"
    aligner._model = MagicMock()
    aligner._model.align.return_value = SimpleNamespace(
        segments=[],
        all_words=lambda: [
            SimpleNamespace(word="First", start=5.0, end=5.4),
            SimpleNamespace(word="line", start=5.4, end=5.8),
        ],
    )
    monkeypatch.setattr(ga_mod, "cari_audio_pendamping", lambda _p: str(audio))
    monkeypatch.setattr(
        aligner,
        "_extract_audio_chunk",
        lambda _s, d, *_a: (Path(d).write_bytes(b"RIFFfake") and True) or True,
    )
    res = aligner.align_lrc_file(
        lrc_path=str(lrc),
        base_folder=str(tmp_path),
        force=True,
        enable_bilingual=False,
        profile="karaoke_bersih",
    )
    assert res == "OK"
    assert aligner.last_align_used_fallback is True
    assert "Fallback" in aligner.last_align_fallback_reason


def test_new_ux_i18n_keys_present_in_both_languages():
    keys = [
        "btn_doctor",
        "btn_doctor_tip",
        "dlg_doctor_title",
        "dlg_doctor_refresh",
        "doc_chk_ffmpeg",
        "doc_chk_gpu",
        "doc_chk_backend",
        "doc_chk_lrclib",
        "doc_chk_opensubtitles",
        "doc_chk_config",
        "btn_select_ready",
        "btn_select_ready_tip",
        "btn_select_needs_check",
        "btn_select_needs_check_tip",
        "tgl_dry_run",
        "tgl_dry_run_tip",
        "status_simulated",
    ]
    for lang in ("id", "en"):
        for k in keys:
            assert k in i18n.TRANSLATIONS[lang], f"Missing i18n key {lang}.{k}"


def test_mark_ok_override_persists_and_keeps_hallucination_detector_strict(tmp_path):
    from core.library_index import (
        LibraryIndex,
        build_media_cache_key,
        detect_file_hallucination,
        enrich_item_metadata,
        has_ignore_hallucination_override,
        is_hallucinated_line,
        save_file_override,
        validate_output_file_on_disk,
    )

    lrc = tmp_path / "hook_song.lrc"
    lrc.write_text(
        "[00:00.65]<00:00.65>Vai <00:00.85>vai <00:01.05>vai <00:01.25>vai <00:01.45>vai\n"
        "[00:05.00]Normal lyric line here\n",
        encoding="utf-8",
    )
    ov_path = str(tmp_path / "file_overrides.json")

    # Anti-hallucination detector itself must stay strict
    assert is_hallucinated_line("<00:00.65>Vai <00:00.85>vai <00:01.05>vai <00:01.25>vai <00:01.45>vai")[0] is True
    assert detect_file_hallucination(str(lrc))[0] is True

    # Before override: flagged as Perlu Cek
    assert validate_output_file_on_disk(str(lrc), overrides_path=ov_path)["valid"] == "0"
    item_before = enrich_item_metadata(
        {"path": str(lrc), "filename": lrc.name, "status": "Optimal", "duration_sec": "120.0"},
        mode="lyrics",
        overrides_path=ov_path,
    )
    assert item_before["status"] == "Perlu Cek"
    assert item_before["hallucination"] == "1"

    # Save persistent Tandai OK override
    key = build_media_cache_key(str(lrc), 120.0)
    save_file_override(key, ignore_hallucination="1", path=ov_path)
    assert has_ignore_hallucination_override(str(lrc), 120.0, path=ov_path) is True
    # Fallback match even if duration differs slightly
    assert has_ignore_hallucination_override(str(lrc), 0.0, path=ov_path) is True

    # After override: valid on disk & enriched as Optimal
    assert validate_output_file_on_disk(str(lrc), overrides_path=ov_path)["valid"] == "1"
    item_after = enrich_item_metadata(
        {"path": str(lrc), "filename": lrc.name, "status": "Perlu Cek", "duration_sec": "120.0"},
        mode="lyrics",
        overrides_path=ov_path,
    )
    assert item_after["status"] == "Optimal"
    assert item_after["hallucination"] == "0"
    assert item_after["ignore_hallucination"] == "1"
    assert item_after["quality_bucket"] == "clean"

    # LibraryIndex in-memory toggle updates counts cleanly
    idx = LibraryIndex()
    idx.set_items([dict(item_before)])
    assert idx.get_counts()["check"] == 1
    assert idx.get_counts()["clean"] == 0
    idx.set_ignore_hallucination(str(lrc), True)
    assert idx.get_counts()["check"] == 0
    assert idx.get_counts()["clean"] == 1
    idx.set_ignore_hallucination(str(lrc), False)
    assert idx.get_counts()["check"] == 1
    assert idx.get_counts()["clean"] == 0

    # Undo override removes flag cleanly
    save_file_override(key, ignore_hallucination="0", path=ov_path)
    assert has_ignore_hallucination_override(str(lrc), 120.0, path=ov_path) is False
    assert validate_output_file_on_disk(str(lrc), overrides_path=ov_path)["valid"] == "0"


def test_mark_ok_i18n_keys_symmetric():
    keys = [
        "ctx_mark_ok",
        "ctx_unmark_ok",
        "mark_ok_saved_log",
        "unmark_ok_saved_log",
        "status_ignored_tip",
    ]
    for lang in ("id", "en"):
        for k in keys:
            assert k in i18n.TRANSLATIONS[lang], f"Missing i18n key {lang}.{k}"
