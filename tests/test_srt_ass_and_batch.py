import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
for root in (str(WORKSPACE_ROOT), str(PROJECT_ROOT)):
    if root not in sys.path:
        sys.path.insert(0, root)

from core.srt_engine import (
    clamp_subtitle_duration,
    probe_media_streams,
    protect_ass_tags,
    restore_ass_tags,
    scan_movie_directory,
    wrap_subtitle_lines,
)
from core.model_selector import MODEL_SMALL, MODEL_TURBO
from core.gpu_aligner import GPUForcedAligner
from core.backup_manager import BackupManager
from core.translator import MultiProviderTranslator
from synclingo.workers.batch_worker import BatchProcessWorker


def test_movie_scan_keeps_videos_without_external_subtitles(tmp_path):
    (tmp_path / "Film-A.mkv").write_bytes(b"fake")
    (tmp_path / "Film-B.mp4").write_bytes(b"fake")
    (tmp_path / "Film-A.srt").write_text(
        "1\n00:00:01,000 --> 00:00:02,000\nHalo\n",
        encoding="utf-8",
    )

    backup = BackupManager(".srt_backup")
    with patch("core.srt_engine.probe_media_streams", return_value={
        "subtitles": [],
        "audio_tracks": [],
        "duration": 10.0,
    }):
        results = scan_movie_directory(str(tmp_path), backup)

    paths = {Path(item["path"]).name for item in results}
    assert "Film-A.srt" in paths
    assert "Film-B.mp4" in paths


def test_ass_tags_and_readability(tmp_path):
    raw = r"{\an8}{\pos(192,32)}{\c&HFFFFFF&}Hello\NWorld"
    protected, tags = protect_ass_tags(raw)
    restored = restore_ass_tags(protected, tags)
    assert restored == raw

    wrapped = wrap_subtitle_lines("word " * 30, max_chars=42, max_lines=2)
    assert len(wrapped.splitlines()) <= 2
    assert all(len(line) <= 42 for line in wrapped.splitlines())

    assert clamp_subtitle_duration(10.0, 10.2) == (10.0, 11.0)
    assert clamp_subtitle_duration(10.0, 20.0) == (10.0, 16.0)


def test_ffprobe_missing_and_timeout_fallback(tmp_path):
    video = tmp_path / "film.mkv"
    video.write_bytes(b"x")
    with patch("core.srt_engine.shutil.which", return_value=None):
        assert probe_media_streams(str(video)) == {
            "duration": 0.0,
            "subtitles": [],
            "audio_tracks": [],
        }
    with patch("core.srt_engine.subprocess.run", side_effect=TimeoutError):
        assert probe_media_streams(str(video), timeout=0.01)["duration"] == 0.0


def test_align_lrc_passes_temporary_wav_not_source_audio(tmp_path):
    audio = tmp_path / "song.flac"
    audio.write_bytes(b"fake")
    lrc = tmp_path / "song.lrc"
    lrc.write_text("[00:00.00] Hello world\n", encoding="utf-8")

    translator = MagicMock(spec=MultiProviderTranslator)
    translator.cache = {}
    aligner = GPUForcedAligner(
        translator=translator,
        backup_manager=BackupManager(".lrc_backup"),
        log_callback=lambda _msg: None,
    )
    aligner.ensure_model_loaded = MagicMock()
    aligner.deteksi_bahasa_lirik = MagicMock(return_value="en")
    aligner._backend = "stable_whisper"
    aligner._loaded_device = "cpu"
    aligner._model = MagicMock()

    captured = {}

    def fake_align(path, *_args, **_kwargs):
        captured["path"] = path
        captured["exists"] = Path(path).is_file()
        captured["suffix"] = Path(path).suffix
        result = MagicMock()
        result.segments = []
        result.all_words.return_value = []
        return result

    aligner._model.align.side_effect = fake_align

    def fake_extract(_source, destination, *_args):
        Path(destination).write_bytes(b"RIFFfakewav")
        return True

    with patch("core.gpu_aligner.cari_audio_pendamping", return_value=str(audio)):
        with patch.object(aligner, "_extract_audio_chunk", side_effect=fake_extract):
            result = aligner.align_lrc_file(
                lrc_path=str(lrc),
                base_folder=str(tmp_path),
                force=True,
                repair_only=True,
                enable_bilingual=False,
            )

    assert result == "OK"
    assert captured["suffix"] == ".wav"
    assert captured["exists"]


def test_batch_cleanup_finally_and_group_order(tmp_path):
    aligner = MagicMock()
    lrc = MagicMock()
    srt = MagicMock()
    worker = BatchProcessWorker(
        items=[],
        config={"mode": "lyrics", "base_folder": str(tmp_path)},
        lrc_engine=lrc,
        srt_engine=srt,
        gpu_aligner=aligner,
    )
    with patch("synclingo.workers.batch_worker.cleanup_gpu_memory") as cleanup:
        worker.run()
        aligner.unload_model.assert_called_once()
        cleanup.assert_called_once()


def test_execute_plan_groups_small_before_turbo(tmp_path):
    small = tmp_path / "small.mp3"
    turbo = tmp_path / "slowed remix.mp3"
    small.write_bytes(b"x")
    turbo.write_bytes(b"x")
    aligner = MagicMock()
    worker = BatchProcessWorker(
        items=[],
        config={},
        lrc_engine=MagicMock(),
        srt_engine=MagicMock(),
        gpu_aligner=aligner,
    )
    plan = worker._build_execution_plan(
        items=[
            {"path": str(turbo), "status": "Siap Generate"},
            {"path": str(small), "status": "Siap Generate"},
        ],
        mode="lyrics",
        generate_only=True,
        repair_only=False,
        use_gpu_word_sync=True,
        softsub_only=False,
        default_model=MODEL_SMALL,
        overrides={},
    )
    models = [assigned for _, assigned, _ in plan]
    assert models.index(MODEL_SMALL) < models.index(MODEL_TURBO)


def test_safe_stop_reaches_model_loader(tmp_path):
    aligner = GPUForcedAligner(
        translator=MagicMock(spec=MultiProviderTranslator),
        backup_manager=BackupManager(".lrc_backup"),
        log_callback=lambda _msg: None,
    )
    aligner._lazy_import_torch = MagicMock()
    with patch("core.gpu_aligner.faster_whisper_cls", MagicMock()):
        try:
            aligner.ensure_model_loaded(
                model_name=MODEL_SMALL,
                device="cuda",
                prefer_faster=True,
                stop_check=lambda: True,
            )
        except RuntimeError as exc:
            assert "Dihentikan pengguna" in str(exc)
        else:
            raise AssertionError("Pemuatan model harus berhenti saat stop_check aktif")


def test_missing_cuda_lib_falls_back_to_cpu_faster_whisper(tmp_path):
    class MockSegment:
        start = 1.0
        end = 2.0
        text = "Hello"
        words = []

    aligner = GPUForcedAligner(
        translator=MagicMock(spec=MultiProviderTranslator),
        backup_manager=BackupManager(".lrc_backup"),
        log_callback=lambda _msg: None,
    )
    aligner._backend = "faster_whisper"
    aligner._loaded_device = "cuda"
    aligner._model = MagicMock()
    aligner._model.transcribe.side_effect = [
        RuntimeError("Library libcublas.so.12 is not found or cannot be loaded"),
        ([MockSegment()], None),
    ]
    aligner._load_audio_as_float32 = MagicMock(return_value=None)

    loaded_devices = []

    def mock_load(*, model_name, device, prefer_faster=True, stop_check=None, **_kwargs):
        loaded_devices.append(device)
        aligner._backend = "faster_whisper"
        aligner._loaded_device = device
        if device == "cpu":
            aligner._model = MagicMock()
            aligner._model.transcribe.return_value = ([MockSegment()], None)

    media = tmp_path / "missing lyrics.flac"
    media.write_bytes(b"fake")
    with patch.object(aligner, "ensure_model_loaded", side_effect=mock_load):
        out = aligner.transcribe_media(
            media_path=str(media),
            base_folder=str(tmp_path),
            model_name=MODEL_SMALL,
            device="cuda",
            source_lang="auto",
            output_format="lrc",
        )
    assert loaded_devices == ["cuda", "cpu"]
    assert out is not None
