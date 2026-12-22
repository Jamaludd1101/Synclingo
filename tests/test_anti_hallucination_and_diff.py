import difflib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.library_index import detect_file_hallucination, is_hallucinated_line
from core.gpu_aligner import filter_hallucinated_segments


def test_repeated_syllables_are_filtered_but_normal_chorus_is_kept():
    bad = "<00:00.65>Vai <00:00.85>vai <00:01.05>vai <00:01.25>vai <00:01.45>vai"
    assert is_hallucinated_line(bad)[0]

    spaced_chorus = "<00:00.65>Vai <00:05.65>vai <00:10.65>vai <00:15.65>vai <00:20.65>vai"
    assert not is_hallucinated_line(spaced_chorus)[0]

    segments = [
        {"start": 0.0, "end": 1.0, "text": "Vai vai"},
        {"start": 8.0, "end": 9.0, "text": "Vai vai"},
    ]
    cleaned, dropped = filter_hallucinated_segments(segments)
    assert dropped == 0
    assert len(cleaned) == 2


def test_diff_handles_empty_new_and_utf8_bom(tmp_path):
    old = tmp_path / "old.lrc"
    new = tmp_path / "new.lrc"
    old.write_text("[00:10.00]Chào buổi sáng", encoding="utf-8-sig")
    new.write_text("[00:10.00]Xin chào", encoding="utf-8")

    old_text = old.read_text(encoding="utf-8-sig")
    new_text = new.read_text(encoding="utf-8")
    diff = list(difflib.unified_diff(old_text.splitlines(), new_text.splitlines()))
    assert diff

    empty = tmp_path / "empty.lrc"
    empty.write_text("", encoding="utf-8")
    assert empty.read_text(encoding="utf-8") == ""


def test_hallucination_cache_is_revalidated_after_repair(tmp_path):
    lrc = tmp_path / "song.lrc"
    lrc.write_text(
        "[00:00.00]<00:00.20>Vai <00:00.40>vai <00:00.60>vai <00:00.80>vai <00:01.00>vai\n",
        encoding="utf-8",
    )
    assert detect_file_hallucination(str(lrc))[0]

    lrc.write_text(
        "[00:00.00]<00:00.65>Vai <00:05.65>vai <00:10.65>vai <00:15.65>vai <00:20.65>vai\n",
        encoding="utf-8",
    )
    assert not detect_file_hallucination(str(lrc))[0]

