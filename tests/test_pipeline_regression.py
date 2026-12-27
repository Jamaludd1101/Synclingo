from __future__ import annotations

from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.backup_manager import BackupManager
from core.gpu_aligner import (
    compute_safe_median_offset,
    enforce_monotonic_timestamp,
    find_separated_vocals_track,
)
from core.library_index import build_media_cache_key, compute_file_hash
from core.lrc_engine import (
    LRCEngine,
    apply_lrc_offset,
    format_lrc_offset_tag,
    parse_lrc_offset_ms,
    scan_lyrics_directory,
    sisipkan_timestamp_kata,
)
from core.model_selector import MODEL_SMALL, MODEL_TURBO, select_whisper_model
from core.online_lyrics import (
    LRCLibClient,
    TrackQuery,
    clean_lyric_metadata_lines,
    split_core_title_and_versions,
    verify_lyrics_against_transcript,
    versions_compatible,
)
from core.srt_engine import (
    SRTEngine,
    build_ffmpeg_audio_extract_cmd,
    format_ass_karaoke_line,
    select_best_audio_track,
)
from core.translator import parse_id_mapped_translation


def test_version_separation_and_rejection():
    core, vers = split_core_title_and_versions("01. Fix You (Live at Sao Paulo) [FLAC]")
    assert core == "Fix You"
    assert "live" in vers
    _, studio_vers = split_core_title_and_versions("Fix You")
    assert studio_vers == frozenset()
    assert versions_compatible(vers, studio_vers) is False
    assert versions_compatible(studio_vers, studio_vers) is True

    # Client harus menolak versi studio saat query meminta versi Live
    def fake_get(url, _headers, _timeout):
        if "/get?" in url:
            return 404, None
        return 200, [
            {
                "trackName": "Fix You",
                "artistName": "Coldplay",
                "duration": 295.0,
                "syncedLyrics": "[00:05.00] Studio line\n",
            }
        ]

    client = LRCLibClient(http_get_json=fake_get, duration_tolerance_sec=3.0)
    match = client.fetch_for_query(
        TrackQuery(artist="Coldplay", title="Fix You (Live)", duration_sec=295.0)
    )
    assert match is None


def test_strict_duration_tolerance_for_synced_lrc():
    def fake_get(url, _headers, _timeout):
        if "/get?" in url:
            return 404, None
        return 200, [
            {
                "trackName": "Starlight",
                "artistName": "Muse",
                "duration": 244.5,  # selisih 4.5s > toleransi 3.0s
                "syncedLyrics": "[00:05.00] Wrong synced version\n",
            }
        ]

    client = LRCLibClient(http_get_json=fake_get, duration_tolerance_sec=3.0)
    assert (
        client.fetch_for_query(TrackQuery(artist="Muse", title="Starlight", duration_sec=240.0))
        is None
    )


def test_clean_metadata_and_transcript_verification():
    raw = (
        "[Verse 1]\n"
        "Written by John Doe\n"
        "Produced by Studio X\n"
        "https://lyrics.example.com/song\n"
        "I am walking down the street (x2)\n"
        "[Chorus]\n"
        "Singing out loud tonight\n"
    )
    cleaned = clean_lyric_metadata_lines(raw)
    assert "[Verse 1]" not in cleaned
    assert "[Chorus]" not in cleaned
    assert "Written by" not in cleaned
    assert "Produced by" not in cleaned
    assert "https://" not in cleaned
    assert "(x2)" not in cleaned
    assert "I am walking down the street" in cleaned
    assert "Singing out loud tonight" in cleaned

    ok, score_ok = verify_lyrics_against_transcript(
        cleaned, "walking down the street singing out loud tonight"
    )
    assert ok is True and score_ok >= 0.5

    bad, score_bad = verify_lyrics_against_transcript(
        cleaned, "completely different unrelated banana spaceship song"
    )
    assert bad is False and score_bad < 0.25


def test_median_offset_correction_and_monotonic_guard():
    # Intro panjang +8.0 detik konsisten di seluruh anchor
    pairs = [(10.0, 18.0), (15.0, 23.1), (20.0, 27.9), (30.0, 38.0)]
    offset = compute_safe_median_offset(pairs)
    assert abs(offset - 8.0) < 0.2

    # Anchor acak / tidak konsisten -> tidak boleh diterapkan
    noisy = [(10.0, 12.0), (15.0, 30.0), (20.0, 15.0), (30.0, 50.0)]
    assert compute_safe_median_offset(noisy) == 0.0

    # Offset di luar batas aman (> 15s) -> ditolak
    too_large = [(10.0, 35.0), (15.0, 40.0), (20.0, 45.0)]
    assert compute_safe_median_offset(too_large) == 0.0

    # Monotonic constraint mencegah reff lompat mundur
    assert enforce_monotonic_timestamp(42.0, 55.0) == 55.0
    assert enforce_monotonic_timestamp(-0.5, None) == 0.0


def test_find_separated_vocals_track():
    with tempfile.TemporaryDirectory() as td:
        audio = Path(td) / "song.flac"
        audio.write_bytes(b"0" * 2048)
        assert find_separated_vocals_track(str(audio)) is None
        vocals = Path(td) / "song_vocals.wav"
        vocals.write_bytes(b"1" * 2048)
        assert find_separated_vocals_track(str(audio)) == str(vocals)


def test_audio_track_selection_and_ffmpeg_cmd():
    tracks = [
        {"audio_index": "0", "lang": "eng", "default": "0"},
        {"audio_index": "1", "lang": "jpn", "default": "1"},
        {"audio_index": "2", "lang": "ind", "default": "0"},
    ]
    assert select_best_audio_track(tracks, preferred_lang="ind") == 2
    assert select_best_audio_track(tracks, preferred_lang="ja") == 1
    assert select_best_audio_track(tracks, preferred_lang="") == 1

    cmd = build_ffmpeg_audio_extract_cmd("ffmpeg", "movie.mkv", "out.wav", start_sec=10.0, duration_sec=30.0, audio_track_index=1)
    assert "-ac" in cmd and "1" in cmd
    assert "-ar" in cmd and "16000" in cmd
    assert "-c:a" in cmd and "pcm_s16le" in cmd
    assert "aresample=async=1:first_pts=0" in cmd
    assert "0:a:1" in cmd


def test_translation_id_mapping_no_shift():
    # Simulasi respons API yang menambahkan newline di dalam kalimat baris 0
    raw = "[[SL0]] Halo dunia\nsemua\n[[SL1]] Selamat pagi!\n[[SL2]] Sampai jumpa."
    mapped = parse_id_mapped_translation(raw, expected_count=3)
    assert mapped == ["Halo dunia semua", "Selamat pagi!", "Sampai jumpa."]

    # Hilang satu ID -> harus mengembalikan None agar caller fallback aman
    assert parse_id_mapped_translation("[[SL0]] Satu\n[[SL2]] Tiga", expected_count=3) is None


def test_model_selector_vram_weighting():
    with tempfile.TemporaryDirectory() as td:
        flac = Path(td) / "ballad.flac"
        flac.write_bytes(b"fake")
        d_low = select_whisper_model(flac, available_vram_mb=2000)
        assert d_low.model == MODEL_SMALL
        d_high = select_whisper_model(flac, available_vram_mb=4096)
        assert d_high.model == MODEL_TURBO


def test_partial_hash_cache_key_and_scan_ignore_backups():
    with tempfile.TemporaryDirectory() as td:
        big = Path(td) / "video.mkv"
        chunk = b"A" * (128 * 1024)
        big.write_bytes(chunk + b"MIDDLE" + chunk + b"TAIL" + chunk)
        h1 = compute_file_hash(str(big))
        k1 = build_media_cache_key(str(big), duration_sec=120.45)

        # Ubah byte di tengah file -> partial hash harus berubah
        data = bytearray(big.read_bytes())
        data[len(data) // 2] = ord("Z")
        big.write_bytes(bytes(data))
        h2 = compute_file_hash(str(big))
        k2 = build_media_cache_key(str(big), duration_sec=120.45)
        assert h1 != h2
        assert k1 != k2

        # File .tmp/.part/.bak tidak boleh ikut terpindai sebagai lirik sumber
        (Path(td) / "song.lrc.tmp").write_text("[00:01.00] temp\n", encoding="utf-8")
        (Path(td) / "song.lrc.part").write_text("[00:01.00] part\n", encoding="utf-8")
        (Path(td) / "song.lrc.bak").write_text("[00:01.00] bak\n", encoding="utf-8")
        (Path(td) / "real.lrc").write_text("[00:01.00] real\n", encoding="utf-8")
        scanned = scan_lyrics_directory(td, BackupManager(".lrc_backup"))
        names = {r["filename"] for r in scanned}
        assert names == {"real.lrc"}


def test_lrc_offset_and_enhanced_word_monotonic_utf8_no_bom():
    lines = ["[offset:+500]", "[00:10.00] Hello world"]
    assert parse_lrc_offset_ms(lines) == 500
    assert format_lrc_offset_tag(500) == "[offset:+500]"
    assert format_lrc_offset_tag(-300) == "[offset:-300]"
    assert abs(apply_lrc_offset(10.0, 500) - 9.5) < 1e-6
    assert abs(apply_lrc_offset(10.0, -500) - 10.5) < 1e-6

    enhanced = sisipkan_timestamp_kata("One two three", 10.0, 13.0, profile="bilingual_lengkap")
    word_times = [int(m) * 60.0 + float(s) for m, s in re.findall(r"<(\d{2}):(\d{2}\.\d{2})>", enhanced)]
    assert len(word_times) >= 3
    assert word_times[0] >= 10.0
    assert all(a <= b for a, b in zip(word_times, word_times[1:]))

    # UTF-8 tanpa BOM & offset diterapkan saat process_file
    with tempfile.TemporaryDirectory() as td:
        lrc_file = Path(td) / "offset_song.lrc"
        # Ditulis dengan BOM untuk memastikan output selalu ditulis ulang tanpa BOM
        lrc_file.write_bytes("\ufeff[offset:+500]\n[00:10.00] Hello world\n".encode("utf-8"))

        class DummyTranslator:
            def translate_many(self, items, **_kw):
                return [f"Halo dunia" for _ in items]

        eng = LRCEngine(DummyTranslator(), BackupManager(".lrc_backup"))
        assert eng.process_file(str(lrc_file), td, enable_bilingual=True, enable_word_sync=True, create_backup=False)
        raw_out = lrc_file.read_bytes()
        assert not raw_out.startswith(b"\xef\xbb\xbf")
        text_out = raw_out.decode("utf-8")
        assert "[00:09.50]" in text_out
        assert "[offset:" not in text_out


def test_srt_comma_sequential_non_overlap_and_ass_kf_exact_sum():
    with tempfile.TemporaryDirectory() as td:
        srt_file = Path(td) / "sample.srt"
        srt_file.write_bytes(
            "\ufeff7\n00:00:01.000 --> 00:00:03.500\nHello there\n\n"
            "9\n00:00:02.000 --> 00:00:04.000\nGeneral Kenobi\n".encode("utf-8")
        )

        class DummyTranslator:
            def translate_many(self, items, **_kw):
                return [f"TR:{t}" for t in items]

        eng = SRTEngine(DummyTranslator(), BackupManager(".sub_backup"))
        assert eng.process_item(str(srt_file), td, enable_bilingual=True, create_backup=False)
        raw = srt_file.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf")
        out = raw.decode("utf-8")
        assert out.startswith("1\n00:00:01,000 --> 00:00:03,500\n")
        assert "\n2\n00:00:03,500 --> 00:00:04,500\n" in out

    # ASS karaoke exact centisecond sum
    ass_line = format_ass_karaoke_line(
        1.00,
        2.37,
        [("One", 1.00, 1.33), ("two", 1.33, 1.81), ("three", 1.81, 2.37)],
        tag="kf",
    )
    assert "0:00:01.00,0:00:02.37" in ass_line
    kf_vals = [int(v) for v in re.findall(r"\{\\kf(\d+)\}", ass_line)]
    assert len(kf_vals) == 3
    assert sum(kf_vals) == 137  # (2.37 - 1.00) * 100


def test_align_lrc_falls_back_to_faster_whisper_without_torch_or_stable_ts(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    import core.gpu_aligner as ga_mod
    from core.backup_manager import BackupManager
    from core.library_index import validate_output_file_on_disk

    monkeypatch.setattr(ga_mod, "torch", None)
    monkeypatch.setattr(ga_mod, "stable_whisper", None)

    audio = tmp_path / "song.flac"
    audio.write_bytes(b"fakeaudio")
    lrc = tmp_path / "song.lrc"
    lrc.write_text("[00:01.00] Hello world\n", encoding="utf-8")

    logs = []
    aligner = ga_mod.GPUForcedAligner(
        translator=MagicMock(),
        backup_manager=BackupManager(str(tmp_path / ".backup")),
        log_callback=logs.append,
    )
    aligner.deteksi_bahasa_lirik = MagicMock(return_value="en")

    load_calls = []

    def fake_load(model_name="small", device="auto", compute_type="int8_float16", prefer_faster=False, stop_check=None):
        load_calls.append((device, prefer_faster))
        if not prefer_faster:
            raise RuntimeError(
                "Pustaka 'stable-ts'/'faster-whisper' atau 'torch' belum terpasang di lingkungan Python ini."
            )
        aligner._backend = "faster_whisper"
        aligner._loaded_device = "cpu"
        aligner._model = MagicMock()

    def fake_extract(_src, dst, *_args):
        Path(dst).write_bytes(b"RIFFfakewav")
        return True

    def fake_transcribe(_wav, _lang, strict_vad=False, vad_enabled=True, stop_check=None):
        return [
            {
                "start": 1.0,
                "end": 1.9,
                "text": "Hello world",
                "words": [
                    {"word": "Hello", "start": 1.0, "end": 1.4},
                    {"word": "world", "start": 1.5, "end": 1.9},
                ],
            }
        ]

    monkeypatch.setattr(ga_mod, "cari_audio_pendamping", lambda _p: str(audio))
    monkeypatch.setattr(aligner, "ensure_model_loaded", fake_load)
    monkeypatch.setattr(aligner, "_extract_audio_chunk", fake_extract)
    monkeypatch.setattr(aligner, "_run_transcribe_once", fake_transcribe)

    res = aligner.align_lrc_file(
        lrc_path=str(lrc),
        base_folder=str(tmp_path),
        force=True,
        enable_bilingual=False,
    )
    assert res == "OK"
    assert any("[ALIGN FALLBACK]" in m for m in logs)
    assert load_calls[-1][1] is True
    disk = validate_output_file_on_disk(str(lrc), media_duration_sec=10.0)
    assert disk["valid"] == "1"


def test_chunked_missing_cuda_lib_falls_back_to_faster_whisper_cpu(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    import core.gpu_aligner as ga_mod
    from core.backup_manager import BackupManager

    monkeypatch.setattr(ga_mod, "torch", None)
    monkeypatch.setattr(ga_mod, "stable_whisper", None)
    monkeypatch.setattr(ga_mod.shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("ffmpeg", "ffprobe") else None)

    video = tmp_path / "movie.mkv"
    video.write_bytes(b"fakevideo")
    out_srt = tmp_path / "movie.srt"

    logs = []
    aligner = ga_mod.GPUForcedAligner(
        translator=MagicMock(),
        backup_manager=BackupManager(str(tmp_path / ".backup")),
        log_callback=logs.append,
    )
    aligner._backend = "faster_whisper"
    aligner._loaded_device = "cuda"

    load_calls = []

    def fake_load(model_name="small", device="auto", compute_type="int8_float16", prefer_faster=False, stop_check=None):
        load_calls.append((device, prefer_faster))
        aligner._backend = "faster_whisper"
        aligner._loaded_device = device

    attempts = {"n": 0}

    def fake_transcribe(*_args, **_kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
        return [{"start": 0.5, "end": 2.0, "text": "Hello chunk"}]

    def fake_extract(_src, dst, *_args, **_kwargs):
        Path(dst).write_bytes(b"RIFFfakewav")
        return True

    monkeypatch.setattr(aligner, "ensure_model_loaded", fake_load)
    monkeypatch.setattr(aligner, "_run_transcribe_once", fake_transcribe)
    monkeypatch.setattr(aligner, "_extract_audio_chunk", fake_extract)
    monkeypatch.setattr(ga_mod, "probe_media_streams", lambda _p, timeout=6.0: {"duration": 1500.0})

    res = aligner.transcribe_media(
        media_path=str(video),
        output_format="srt",
        base_folder=str(tmp_path),
        output_path=str(out_srt),
        model_name="small",
        device="cuda",
        source_lang="en",
    )
    assert res == str(out_srt)
    # Must fall back to cpu with prefer_faster=True, never prefer_faster=False
    assert ("cpu", True) in load_calls
    assert all(pf is True for _dev, pf in load_calls)


def test_main_window_close_event_waits_for_active_and_retired_scan_workers():
    import ast
    src = Path("ui/main_window.py").read_text(encoding="utf-8")
    assert "self._append_log(" not in src, "Found broken self._append_log call in ui/main_window.py"
    tree = ast.parse(src)
    close_fn = None
    for cls in [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SyncLingoMainWindow"]:
        for m in cls.body:
            if isinstance(m, ast.FunctionDef) and m.name == "closeEvent":
                close_fn = m
                break
    assert close_fn is not None
    close_src = ast.get_source_segment(src, close_fn)
    assert "active_scan = self._scan_worker" in close_src
    assert "self._retired_workers" in close_src
    assert ".wait(3000)" in close_src


def test_no_undefined_imports_in_batch_worker_and_widgets():
    import ast
    for rel, required in [
        ("workers/batch_worker.py", {"LRCLibClient", "OpenSubtitlesClient", "DEFAULT_NEG_CACHE_PATH", "DEFAULT_OS_NEG_CACHE_PATH"}),
        ("ui/widgets.py", {"clean_external_process_env"}),
    ]:
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    imported.add(alias.asname or alias.name)
        missing = required - imported
        assert not missing, f"{rel} missing imports: {sorted(missing)}"


def test_align_lrc_mood_low_coverage_falls_back_and_omits_marker(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import core.gpu_aligner as ga_mod
    from core.backup_manager import BackupManager
    from core.lrc_engine import TAG_MARKER_GPU

    audio = tmp_path / "mood.flac"
    audio.write_bytes(b"fake")
    lrc = tmp_path / "mood.lrc"
    lrc.write_text(
        "[00:05.00] First line here\n"
        "[00:10.00] Second missing line\n"
        "[00:15.00] Third missing line\n"
        "[00:20.00] Fourth missing line\n",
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

    # Only the first line's words are returned; segment count != line count
    fake_res = SimpleNamespace(
        segments=[],
        all_words=lambda: [
            SimpleNamespace(word="First", start=5.0, end=5.4),
            SimpleNamespace(word="line", start=5.4, end=5.8),
            SimpleNamespace(word="here", start=5.8, end=6.2),
        ],
    )
    aligner._model.align.return_value = fake_res

    def fake_extract(_src, dst, *_args):
        Path(dst).write_bytes(b"RIFFfakewav")
        return True

    monkeypatch.setattr(ga_mod, "cari_audio_pendamping", lambda _p: str(audio))
    monkeypatch.setattr(aligner, "_extract_audio_chunk", fake_extract)

    res = aligner.align_lrc_file(
        lrc_path=str(lrc),
        base_folder=str(tmp_path),
        force=True,
        enable_bilingual=False,
        profile="karaoke_bersih",
    )
    assert res == "OK"
    out = lrc.read_text(encoding="utf-8")
    # Every lyric line must retain <mm:ss.xx> word timestamps (no naked words after line 1)
    lyric_lines = [ln for ln in out.splitlines() if ln.startswith("[00:") and ln.split("]", 1)[1].strip()]
    assert len(lyric_lines) >= 4
    for ln in lyric_lines[:4]:
        assert "<" in ln, f"Line lost word timestamps: {ln}"
    # Majority (3/4) fell back, so TAG_MARKER_GPU must NOT be written
    assert TAG_MARKER_GPU not in out


def test_translator_does_not_mutate_target_lang_and_logs_errors(monkeypatch):
    from core.translator import MultiProviderTranslator

    logs = []
    tr = MultiProviderTranslator(target_lang="id", log_callback=logs.append)
    monkeypatch.setattr(tr, "_p_bing_batch", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("bing down")))
    monkeypatch.setattr(tr, "_p_google_chrome", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("chrome down")))
    monkeypatch.setattr(tr, "_p_google_gtx", lambda text, _s, target_lang=None: f"{target_lang}:{text}")
    monkeypatch.setattr(tr, "_p_mymemory", lambda text, _s, target_lang=None: f"{target_lang}:{text}")
    monkeypatch.setattr("time.sleep", lambda _s: None)

    out = tr.translate_one("Hello", sumber="en", target_lang="ja")
    assert out == "ja:Hello"
    assert tr.target_lang == "id", "translate_one must not mutate self.target_lang"
    assert any("bing down" in m or "chrome down" in m for m in logs)


def test_rapikan_bilingual_groups_2_and_3_digit_timestamps(tmp_path):
    from unittest.mock import MagicMock
    from core.backup_manager import BackupManager
    from core.lrc_engine import LRCEngine

    lrc = tmp_path / "ts_digits.lrc"
    lrc.write_text(
        "[00:13.230] Hello world\n"
        "[00:13.23] (Halo dunia)\n"
        "[00:16.00] Next line\n"
        "[00:16.00] (Baris berikut)\n",
        encoding="utf-8",
    )
    eng = LRCEngine(translator=MagicMock(), backup_manager=BackupManager(str(tmp_path / ".backup")))
    lines = lrc.read_text(encoding="utf-8").splitlines(keepends=True)
    changed = eng._rapikan_bilingual_eksisting(
        lrc_path=str(lrc),
        lines=lines,
        enc="utf-8",
        base_folder=str(tmp_path),
        enable_word_sync=True,
        create_backup=False,
        profile="karaoke_bersih",
    )
    assert isinstance(changed, bool)
    out = lrc.read_text(encoding="utf-8")
    # Translation line must remain wrapped as (Halo dunia) and not get karaoke word tags
    trans_lines = [ln for ln in out.splitlines() if "Halo dunia" in ln]
    assert len(trans_lines) == 1
    assert "<" not in trans_lines[0]
