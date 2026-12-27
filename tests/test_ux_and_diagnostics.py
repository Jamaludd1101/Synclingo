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


def test_load_wav_pcm_float32_avoids_ffmpeg_in_bundle(tmp_path):
    import struct, wave
    import core.gpu_aligner as ga_mod

    wav_path = tmp_path / "sample.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<4h", 0, 16384, -16384, 32767))

    aligner = ga_mod.GPUForcedAligner(
        translator=MagicMock(),
        backup_manager=MagicMock(),
        log_callback=lambda _m: None,
    )
    arr = aligner._load_wav_pcm_float32(str(wav_path))
    if arr is not None:
        assert len(arr) == 4
        assert abs(float(arr[1]) - 0.5) < 1e-4

    bad_wav = tmp_path / "bad.wav"
    bad_wav.write_bytes(b"not-a-wav")
    assert aligner._load_wav_pcm_float32(str(bad_wav)) is None


def test_export_universal_lrc_spaces_duplicate_word_timestamps():
    from core.lrc_engine import LyricLine, LyricWord, export_universal_lrc

    line = LyricLine(
        start=36.50,
        words=[
            LyricWord(text="You", start=36.50, end=36.50),
            LyricWord(text="can", start=36.50, end=36.50),
            LyricWord(text="move", start=36.50, end=36.50),
        ],
    )
    out = export_universal_lrc([line], profile="karaoke_bersih", emit_zero_offset_header=False)
    assert "<00:36.50>You" in out
    assert "<00:36.58>can" in out
    assert "<00:36.66>move" in out


def test_strip_trailing_blank_timestamps_removes_empty_tail():
    from core.lrc_engine import strip_trailing_blank_timestamps

    lines = [
        "[00:10.00] Hello world\n",
        "[02:56.44]\n",
        "[03:11.38]  \n",
        "\n",
    ]
    cleaned = strip_trailing_blank_timestamps(lines)
    assert cleaned == ["[00:10.00] Hello world\n"]


def test_gpu_format_segments_spaces_duplicate_words_and_omits_blank_tail():
    import core.gpu_aligner as ga_mod

    aligner = ga_mod.GPUForcedAligner(
        translator=MagicMock(),
        backup_manager=MagicMock(),
        log_callback=lambda _m: None,
    )
    segments = [
        {
            "start": 36.50,
            "end": 37.20,
            "text": "You can move",
            "words": [
                {"word": "You", "start": 36.50, "end": 36.50},
                {"word": "can", "start": 36.50, "end": 36.50},
                {"word": "move", "start": 36.50, "end": 36.50},
            ],
        }
    ]
    out = aligner._format_segments(segments, "lrc", profile="karaoke_bersih")
    assert "<00:36.50>You" in out
    assert "<00:36.58>can" in out
    assert "<00:36.66>move" in out
    last_line = out.strip().splitlines()[-1]
    assert "move" in last_line


def test_sanitize_lrc_lines_all_four_rules():
    from core.lrc_engine import sanitize_lrc_lines

    raw = [
        "[ti:Test Track]\n",
        "[re:stable-ts]\n",
        "[00:40.00]   \n",
        "[00:36.50] <00:36.50>You<00:36.50>can   <00:36.50>move <00:37.20>now\n",
        "[00:36.51] (<00:36.51>Kamu bisa bergerak sekarang)\n",
        "[00:10.00] <00:10.00>Earlier line\n",
        "[00:37.80]\n",
        "[03:11.38]\n",
    ]
    cleaned = sanitize_lrc_lines(raw, profile="bilingual_lengkap")
    joined = "".join(cleaned)

    # Header [re:stable-ts] preserved
    assert "[ti:Test Track]\n" in joined
    assert "[re:stable-ts]\n" in joined

    # Empty timestamp lines removed (both mid-file and tail)
    assert "[00:40.00]" not in joined
    assert "[00:37.80]" not in joined
    assert "[03:11.38]" not in joined

    # Chronological order: 00:10.00 comes before 00:36.50
    idx_early = next(i for i, ln in enumerate(cleaned) if ln.startswith("[00:10.00]"))
    idx_late = next(i for i, ln in enumerate(cleaned) if ln.startswith("[00:36.50] <"))
    assert idx_early < idx_late

    # Cluster split (<0.06s) distributed without colliding with <00:37.20>now
    late_line = cleaned[idx_late].strip()
    assert "<00:36.50>You <00:36.57>can <00:36.63>move <00:37.20>now" in late_line or (
        "<00:36.50>You " in late_line
        and "can " in late_line
        and "move <00:37.20>now" in late_line
    )
    # Single space between tokens (no glued ><)
    assert "You<" not in late_line

    # Last word gets closing highlight tag >= 0.25s after last word start (37.20 + 0.30 = 37.50)
    assert late_line.endswith("<00:37.50>")

    # Translation line locked to exact 0.00s parent timestamp & has zero <...> word tags
    tr_line = cleaned[idx_late + 1].strip()
    assert tr_line == "[00:36.50] (Kamu bisa bergerak sekarang)"
    assert "<" not in tr_line


def test_sanitize_lrc_lines_closing_tag_capped_before_next_line():
    from core.lrc_engine import sanitize_lrc_lines

    raw = [
        "[00:10.00] <00:10.00>Hi\n",
        "[00:10.20] <00:10.20>Next\n",
    ]
    cleaned = sanitize_lrc_lines(raw, profile="bilingual_lengkap")
    # Next line is at 10.20 -> cap closing tag at 10.18
    assert "<00:10.17>" in cleaned[0]


def test_sanitize_lrc_lines_karaoke_bersih_no_forced_closing_tag():
    from core.lrc_engine import sanitize_lrc_lines

    raw = [
        "[00:10.00] <00:10.00>One <00:10.00>two\n",
    ]
    cleaned = sanitize_lrc_lines(raw, profile="karaoke_bersih")
    assert not cleaned[0].strip().endswith(">")
    assert "<00:10.00>One <00:10.18>two" in cleaned[0]


def test_deduplicate_and_merge_entries_handles_dups_and_adlibs():
    from core.lrc_engine import deduplicate_and_merge_entries

    raw = [
        (37.42, "[00:37.42]", "Bow bow bow", ""),
        (37.42, "[00:37.42]", "Bow bow bow", ""),
        (37.50, "[00:37.50]", "yeah yeah", ""),
        (40.00, "[00:40.00]", "This is a full first sentence here now", ""),
        (40.10, "[00:40.10]", "This is another full second sentence here now", ""),
    ]
    out = deduplicate_and_merge_entries(raw, min_line_gap=0.25)
    assert len(out) == 3
    assert out[0][2] == "Bow bow bow (yeah yeah)"
    assert out[1][0] == 40.00
    assert out[2][0] >= 40.25


def test_strip_and_reinsert_backing_vocals():
    from core.lrc_engine import reinsert_backing_vocals, strip_backing_vocals

    main_txt, extracted = strip_backing_vocals("Stand tall (yeah yeah we rise) tonight")
    assert main_txt == "Stand tall tonight"
    assert len(extracted) == 1
    assert extracted[0][0] == 2
    assert extracted[0][1] == "(yeah yeah we rise)"

    aligned = [
        (10.0, 10.4, "Stand"),
        (10.4, 10.8, "tall"),
        (12.2, 12.6, "tonight"),
    ]
    merged = reinsert_backing_vocals(aligned, extracted, line_start_ts=10.0, next_line_ts=13.0)
    words = [w[2] for w in merged]
    assert words == ["Stand", "tall", "(yeah", "yeah", "we", "rise)", "tonight"]
    assert all(w[0] is not None for w in merged)


def test_trim_intro_stretch_and_word_duration_anti_stretch():
    from core.lrc_engine import trim_intro_stretch_and_word_duration

    words = [
        (10.0, 12.0, "He"),
        (12.18, 12.50, "said"),
        (12.50, 14.50, "dreams"),
    ]
    new_ts, out = trim_intro_stretch_and_word_duration(words, line_ts=10.0, prev_line_ts=8.0, max_word_dur=1.2)
    # Gap between He (10.0) and said (12.18) > 1.0 -> shifted near 12.18 - 0.35 = 11.83
    assert abs(new_ts - 11.83) < 0.02
    assert abs(out[0][0] - 11.83) < 0.02
    # Normal non-final word capped <= 1.2s; final elongated 'dreams' kept > 1.2s
    assert (out[0][1] - out[0][0]) <= 1.21
    assert (out[2][1] - out[2][0]) > 1.2


def test_weighted_cluster_distribution_proportional_to_word_length():
    from core.lrc_engine import _estimate_word_weight, sanitize_lrc_lines

    assert _estimate_word_weight("extraordinary") > _estimate_word_weight("I")
    raw = [
        "[00:10.00] <00:10.00>I <00:10.00>extraordinary <00:10.00>go <00:11.00>end\n",
    ]
    out = sanitize_lrc_lines(raw, profile="karaoke_bersih")
    assert "<00:10.00>I " in out[0]
    assert "<00:11.00>end" in out[0]
    # 'go' should start noticeably further from 'extraordinary' than 'extraordinary' from 'I'
    import re
    ts = [float(m.split(":")[1]) for m in re.findall(r"<(\d+:\d+\.\d+)>", out[0])]
    assert (ts[2] - ts[1]) > (ts[1] - ts[0])


def test_translator_accepts_song_context_without_breaking_cache(tmp_path):
    from core.translator import MultiProviderTranslator

    logs = []
    tm = MultiProviderTranslator(cache_file=str(tmp_path / "cache.json"), log_callback=logs.append)
    tm.cache["Hello world"] = "Halo dunia"
    res = tm.translate_many(
        ["Hello world"],
        sumber="en",
        target_lang="id",
        song_context={"title": "Hall of Fame", "artist": "The Script", "full_lyrics": "Hello world"},
    )
    assert res == ["Halo dunia"]
    assert any("KONTEKS LAGU" in m and "Hall of Fame" in m for m in logs)


def test_run_stable_ts_align_falls_back_when_torch_jit_load_missing():
    from core.gpu_aligner import GPUForcedAligner

    calls = []

    class DummyModel:
        def align(self, audio, text, **kwargs):
            calls.append(kwargs)
            if kwargs.get("vad"):
                raise AttributeError("module 'torch.jit' has no attribute 'load'")
            return {"ok": True}

    logs = []
    aligner = GPUForcedAligner(translator=None, backup_manager=None, log_callback=logs.append)
    aligner._model = DummyModel()
    aligner._torch_jit_load_available = lambda: True

    res = aligner._run_stable_ts_align("fake.wav", "hello", "en")
    assert res == {"ok": True}
    assert calls[0].get("vad") is True
    assert "vad" not in calls[1]
    assert calls[1].get("suppress_silence") is True


def test_trim_intro_stretch_handles_none_prev_line_ts():
    from core.lrc_engine import trim_intro_stretch_and_word_duration

    words = [(0.50, 0.80, "He"), (2.68, 2.95, "said"), (3.00, 3.40, "run")]
    new_ts, out = trim_intro_stretch_and_word_duration(words, line_ts=0.50, prev_line_ts=None)
    assert new_ts == pytest.approx(2.33, abs=0.02) if "pytest" in globals() else abs(new_ts - 2.33) < 0.02
    assert abs(out[0][0] - 2.33) < 0.02


def test_detect_file_hallucination_ignores_legitimate_reference_repeats(tmp_path):
    from core.library_index import detect_file_hallucination

    lrc = tmp_path / "bow.lrc"
    lrc.write_text(
        "[00:10.00] <00:10.00>Bow <00:10.20>bow <00:10.40>bow <00:10.60>bow <00:10.80>bow\n",
        encoding="utf-8",
    )
    # Tanpa referensi -> tetap terdeteksi
    bad_no_ref, _ = detect_file_hallucination(str(lrc))
    assert bad_no_ref is True
    # Dengan referensi lirik asli -> tidak dianggap halusinasi
    bad_with_ref, _ = detect_file_hallucination(
        str(lrc),
        reference_text="[00:10.00] Bow bow bow bow bow\n",
    )
    assert bad_with_ref is False


def test_reinsert_backing_vocals_caps_adlib_at_1_sec():
    from core.lrc_engine import reinsert_backing_vocals

    aligned = [(10.0, 10.5, "Standing"), (10.5, 11.0, "tall")]
    out = reinsert_backing_vocals(aligned, [(2, "(yeah oh)")], line_start_ts=10.0, next_line_ts=20.0)
    adlib_words = out[2:]
    assert len(adlib_words) == 2
    assert (adlib_words[-1][1] - adlib_words[0][0]) <= 1.01


def test_sanitize_lrc_inserts_instrumental_break_only_mid_song():
    from core.lrc_engine import sanitize_lrc_lines

    raw = [
        "[00:10.00] <00:10.00>First <00:10.30>line<00:10.60>\n",
        "[00:16.00] <00:16.00>After <00:16.30>break<00:16.60>\n",
        "[00:25.00]\n",
    ]
    cleaned = sanitize_lrc_lines(raw, profile="bilingual_lengkap", keep_closing_blank=False)
    # Baris kosong penanda jeda instrumen tengah (> 3.5s) disisipkan
    assert any(l.strip() == "[00:10.65]" for l in cleaned), cleaned
    # EOF kosong tetap dibersihkan
    assert cleaned[-1].strip().startswith("[00:16.00]"), cleaned


def test_sanitize_lrc_repairs_dtw_collapse_under_0_30s():
    from core.lrc_engine import sanitize_lrc_lines

    raw = [
        "[00:10.00] <00:10.00>One <00:10.01>two <00:10.02>three <00:10.03>four<00:10.04>\n",
        "[00:12.00] <00:12.00>Next\n",
    ]
    cleaned = sanitize_lrc_lines(raw, profile="bilingual_lengkap")
    assert "<00:10.00>One" in cleaned[0]
    assert "<00:10.04>" not in cleaned[0], cleaned[0]


def test_gpu_aligner_sends_initial_prompt():
    from core.gpu_aligner import GPUForcedAligner, WHISPER_LYRICS_INITIAL_PROMPT

    captured = {}
    class DummyModel:
        def align(self, audio, text, **kwargs):
            captured.update(kwargs)
            return {"ok": True}

    a = GPUForcedAligner(translator=None, backup_manager=None)
    a._model = DummyModel()
    a._torch_jit_load_available = lambda: False
    a._run_stable_ts_align("fake.wav", "hello", "en")
    assert captured.get("initial_prompt") == WHISPER_LYRICS_INITIAL_PROMPT
