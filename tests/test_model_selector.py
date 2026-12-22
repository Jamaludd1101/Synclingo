from pathlib import Path
import sys
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.model_selector import (
    MODEL_SMALL,
    MODEL_TURBO,
    group_items_by_model,
    read_embedded_lyrics,
    select_whisper_model,
)


def test_density_title_and_embedded_lyrics(tmp_path):
    audio = tmp_path / "night slowed remix.flac"
    audio.write_bytes(b"fake")

    tags = {
        "TITLE": ["Night Phonk"],
        "EMBEDDED_LYRICS": ["First line\nSecond line"],
        "GENRE": ["Electronic"],
    }
    with patch("core.model_selector._read_audio_tags", return_value=tags):
        decision = select_whisper_model(audio, chars_per_sec=19.0)
        assert decision.model == MODEL_SMALL  # minimal-vocal title precedence
        assert decision.has_embedded_lyrics
        assert read_embedded_lyrics(audio) == "First line\nSecond line"

    with patch("core.model_selector._read_audio_tags", return_value={"GENRE": ["Rap"]}):
        assert select_whisper_model(audio, chars_per_sec=12).model == MODEL_TURBO


def test_manual_overrides_and_group_order(tmp_path):
    small = tmp_path / "normal.mp3"
    turbo = tmp_path / "slowed.mp3"
    small.write_bytes(b"x")
    turbo.write_bytes(b"x")

    grouped = group_items_by_model(
        [(small, 10.0), (turbo, 20.0)],
        mode="auto",
        overrides={str(small): "large-v3-turbo", str(turbo): "small"},
    )
    assert [name for name, _ in grouped] == [MODEL_SMALL, MODEL_TURBO]
    buckets = {name: entries for name, entries in grouped}
    assert buckets[MODEL_SMALL][0][1].model == MODEL_SMALL
    assert buckets[MODEL_TURBO][0][1].model == MODEL_TURBO


def test_phonk_takes_small_even_without_embedded_text(tmp_path):
    audio = tmp_path / "Track [phonk].ogg"
    audio.write_bytes(b"x")
    with patch("core.model_selector._read_audio_tags", return_value={"GENRE": ["Brazilian Phonk"]}):
        decision = select_whisper_model(audio)
        assert decision.model == MODEL_SMALL

