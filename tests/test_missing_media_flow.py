"""
Unit test untuk alur transkripsi murni media tanpa file teks & tanpa metadata MusicBrainz.
Dapat dijalankan dengan:
    pytest tests/test_missing_media_flow.py
atau:
    python3 tests/test_missing_media_flow.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import MagicMock, patch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.backup_manager import BackupManager
from core.gpu_aligner import GPUForcedAligner, _patch_pyav_metadata_errors
from core.library_index import enrich_item_metadata
from core.lrc_engine import inspect_audio_without_lrc
from core.model_selector import extract_media_metadata_fallback
from core.srt_engine import STATUS_NO_TEXT
from core.translator import MultiProviderTranslator


class _MockWord:
    def __init__(self, word: str, start: float, end: float):
        self.word = word
        self.start = start
        self.end = end


class _MockSeg:
    def __init__(self, start: float, end: float, text: str, words=None):
        self.start = start
        self.end = end
        self.text = text
        self.words = words or []


def _make_aligner(tmp_dir: Path, backup_dir: str = ".lrc_backup") -> tuple[GPUForcedAligner, list[str]]:
    logs: list[str] = []
    translator = MagicMock(spec=MultiProviderTranslator)
    translator.cache = {}
    backup_mgr = BackupManager(backup_dir)
    aligner = GPUForcedAligner(translator=translator, backup_manager=backup_mgr, log_callback=logs.append)
    aligner._backend = "faster_whisper"
    aligner._loaded_model_name = "small"
    aligner._loaded_device = "cpu"
    aligner._loaded_compute_type = "int8"
    return aligner, logs


def test_song_without_lrc_and_without_musicbrainz_metadata(tmp_path: Path | None = None) -> None:
    """(a) Lagu 01. C01.flac tanpa .lrc & tanpa tag MusicBrainz -> fallback metadata + header LRC atomik."""
    ctx = None
    if tmp_path is None:
        ctx = tempfile.TemporaryDirectory()
        tmp_path = Path(ctx.name)
    try:
        artist_dir = tmp_path / "Synthwave Artist"
        artist_dir.mkdir(parents=True, exist_ok=True)
        audio_file = artist_dir / "01. C01.flac"
        audio_file.write_bytes(b"fake-flac-bytes")

        # Pastikan fallback metadata membersihkan nomor trek dan memakai folder induk
        meta = extract_media_metadata_fallback(audio_file)
        assert meta["title"] == "C01", meta
        assert meta["artist"] == "Synthwave Artist", meta
        assert meta["has_musicbrainz"] is False

        # Pastikan enrich_item_metadata tidak memicu embedded lyrics
        item = enrich_item_metadata(inspect_audio_without_lrc(str(audio_file)), mode="lyrics")
        assert item["status"] == "Siap Generate"
        assert item["has_embedded_lyrics"] == "0"
        assert item["meta_title"] == "C01"
        assert item["meta_artist"] == "Synthwave Artist"

        aligner, logs = _make_aligner(tmp_path)
        aligner._model = MagicMock()
        captured_kwargs: dict = {}

        def fake_transcribe(_path, **kwargs):
            captured_kwargs.update(kwargs)
            return [_MockSeg(1.0, 4.5, "Hello night sky", [_MockWord("Hello", 1.0, 1.8), _MockWord("night", 1.9, 2.5), _MockWord("sky", 2.6, 3.5)])], None

        aligner._model.transcribe.side_effect = fake_transcribe
        with patch.object(aligner, "ensure_model_loaded", return_value=None), patch.object(
            aligner, "_load_audio_as_float32", return_value=np.zeros(1600, dtype=np.float32)
        ):
            with patch.object(aligner, "align_lrc_file", side_effect=AssertionError("Forced alignment tidak boleh dipanggil")):
                out = aligner.transcribe_media(
                    media_path=str(audio_file),
                    base_folder=str(tmp_path),
                    model_name="small",
                    device="cpu",
                    source_lang="auto",
                    output_format="lrc",
                    strict_vad=False,
                )

        assert out is not None and os.path.isfile(out)
        assert captured_kwargs.get("language") is None, f"Harus auto-detect (None), bukan {captured_kwargs.get('language')}"
        content = Path(out).read_text(encoding="utf-8")
        assert "[ti:C01]" in content, content
        assert "[ar:Synthwave Artist]" in content, content
        assert "[length:00:04]" in content or "[length:00:05]" in content, content
        assert "Hello" in content and "sky" in content
    finally:
        if ctx is not None:
            ctx.cleanup()


def test_video_without_srt_and_without_softsub(tmp_path: Path | None = None) -> None:
    """(b) Video tanpa .srt & tanpa softsub -> diarahkan langsung ke transkripsi .srt."""
    ctx = None
    if tmp_path is None:
        ctx = tempfile.TemporaryDirectory()
        tmp_path = Path(ctx.name)
    try:
        video_file = tmp_path / "Example.Movie.2026.mkv"
        video_file.write_bytes(b"fake-mkv-bytes")

        aligner, logs = _make_aligner(tmp_path, backup_dir=".srt_backup")
        aligner._model = MagicMock()
        captured_kwargs: dict = {}

        def fake_transcribe(_path, **kwargs):
            captured_kwargs.update(kwargs)
            return [_MockSeg(0.5, 3.0, "Welcome back everyone.")], None

        aligner._model.transcribe.side_effect = fake_transcribe
        with patch.object(aligner, "ensure_model_loaded", return_value=None), patch.object(
            aligner, "_load_audio_as_float32", return_value=np.zeros(1600, dtype=np.float32)
        ):
            with patch("core.gpu_aligner.probe_media_streams", return_value={"duration": 120.0, "subtitles": [], "audio_tracks": []}):
                out = aligner.transcribe_media(
                    media_path=str(video_file),
                    base_folder=str(tmp_path),
                    model_name="large-v3-turbo",
                    device="cpu",
                    source_lang="auto",
                    output_format="srt",
                    strict_vad=True,
                )

        assert out is not None and out.endswith(".srt") and os.path.isfile(out)
        assert captured_kwargs.get("language") is None
        srt_text = Path(out).read_text(encoding="utf-8")
        assert "-->" in srt_text
        assert "Welcome back everyone." in srt_text
        assert STATUS_NO_TEXT == "Siap Generate"
    finally:
        if ctx is not None:
            ctx.cleanup()


def test_failed_audio_extraction_never_falls_back_to_raw_path(tmp_path: Path | None = None) -> None:
    """Jika FFmpeg gagal, faster-whisper tidak boleh menerima kembali FLAC/MP4 mentah."""
    ctx = None
    if tmp_path is None:
        ctx = tempfile.TemporaryDirectory()
        tmp_path = Path(ctx.name)
    try:
        media_file = tmp_path / "broken.flac"
        media_file.write_bytes(b"not-a-real-flac")
        aligner, _logs = _make_aligner(tmp_path)
        aligner._model = MagicMock()
        aligner.last_audio_error = "FFmpeg gagal membaca audio uji"

        with patch.object(aligner, "_load_audio_as_float32", return_value=None):
            try:
                aligner._run_transcribe_once(str(media_file), None, False)
            except RuntimeError as exc:
                assert "FFmpeg gagal membaca audio uji" in str(exc)
            else:
                raise AssertionError("Ekstraksi gagal harus menghasilkan RuntimeError")

        aligner._model.transcribe.assert_not_called()
    finally:
        if ctx is not None:
            ctx.cleanup()


def test_pyav_metadata_errors_compatibility(tmp_path: Path | None = None) -> None:
    """PyAV 19 compatibility: faster-whisper metadata_errors must not leak as TypeError."""
    ctx = None
    if tmp_path is None:
        ctx = tempfile.TemporaryDirectory()
        tmp_path = Path(ctx.name)
    try:
        import av
        import wave

        wav_path = tmp_path / "compat.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\0\0" * 1600)

        _patch_pyav_metadata_errors()
        with av.open(str(wav_path), mode="r", metadata_errors="ignore") as container:
            assert container is not None
    finally:
        if ctx is not None:
            ctx.cleanup()


def test_vad_retry_on_empty_strict_output(tmp_path: Path | None = None) -> None:
    """(c) Retry VAD otomatis 1x saat strict_vad=True mengembalikan segmen kosong."""
    ctx = None
    if tmp_path is None:
        ctx = tempfile.TemporaryDirectory()
        tmp_path = Path(ctx.name)
    try:
        audio_file = tmp_path / "02. Slowed Track (slowed).flac"
        audio_file.write_bytes(b"fake-audio")

        aligner, logs = _make_aligner(tmp_path)
        calls: list[bool] = []

        def fake_once(_path, _lang, strict_vad, offset_sec=0.0, **kwargs):
            calls.append(strict_vad)
            if strict_vad:
                return []  # percobaan pertama kosong
            return [{"start": 2.0, "end": 5.0, "text": "Recovered vocal line", "words": []}]

        with patch.object(aligner, "ensure_model_loaded", return_value=None):
            with patch.object(aligner, "_run_transcribe_once", side_effect=fake_once):
                out = aligner.transcribe_media(
                    media_path=str(audio_file),
                    base_folder=str(tmp_path),
                    model_name="large-v3-turbo",
                    device="cpu",
                    source_lang="auto",
                    output_format="lrc",
                    strict_vad=True,
                )

        assert calls == [True, False], f"Harus retry VAD longgar sekali: {calls}"
        assert out is not None and os.path.isfile(out)
        assert any("[VAD RETRY]" in ln for ln in logs), logs
        assert "Recovered vocal line" in Path(out).read_text(encoding="utf-8")

        # Uji kasus kedua percobaan sama-sama kosong -> last_error terisi jelas
        calls_empty: list[bool] = []

        def fake_always_empty(_path, _lang, strict_vad, offset_sec=0.0, **kwargs):
            calls_empty.append(strict_vad)
            return []

        with patch.object(aligner, "ensure_model_loaded", return_value=None):
            with patch.object(aligner, "_run_transcribe_once", side_effect=fake_always_empty):
                out2 = aligner.transcribe_media(
                    media_path=str(audio_file),
                    base_folder=str(tmp_path),
                    model_name="large-v3-turbo",
                    device="cpu",
                    source_lang="auto",
                    output_format="lrc",
                    strict_vad=True,
                )

        assert out2 is None
        assert calls_empty == [True, False], calls_empty
        assert "retry VAD longgar" in aligner.last_error, aligner.last_error
    finally:
        if ctx is not None:
            ctx.cleanup()


if __name__ == "__main__":
    test_song_without_lrc_and_without_musicbrainz_metadata()
    test_video_without_srt_and_without_softsub()
    test_vad_retry_on_empty_strict_output()
    print("[OK] All 3 missing-media flow unit tests passed.")
