r"""
Unit test verifikasi pembaruan v4 SyncLingo (kompatibel pytest & eksekusi langsung):
1. Penguncian status GPU Aligned (aligned_verified=True + mtime_ns + content hash)
2. Format durasi ramah baca (ID/EN), label tombol proses dinamis, & DiffDiskCache LRU
3. Penghapusan checkbox Pilih Semua, toggle Target Saja saling eksklusif, & paritas i18n
4. Mode Target-Only semua bahasa (JP/EN): {\p1} utuh, karaoke {\k...} utuh, tag HTML .srt,
   pemisah 2 pembicara, urutan event .ass asli, & fallback API aman
5. Runner subprocess spawn terisolasi & pembersihan memori
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import library_index as lib_idx
from core import srt_engine as srt_mod
from ui import formatters as fmt
from ui import i18n
from workers import subprocess_runner as sub_run


def test_aligned_verified_locks_gpu_aligned_status():
    with tempfile.TemporaryDirectory() as td:
        lrc_path = os.path.join(td, "01. RapFast.lrc")
        content = (
            "[00:00.00] <00:00.00>Go <00:00.15>go <00:00.30>go <00:00.45>go <00:00.60>go\n"
            "[00:02.00] <00:02.00>Chorus <00:02.50>line <00:03.00>here\n"
        )
        with open(lrc_path, "w", encoding="utf-8") as f:
            f.write(content)

        cache_file = os.path.join(td, "library_cache.json")
        with patch.object(lib_idx, "LIBRARY_CACHE_PATH", cache_file), patch.object(lib_idx, "CACHE_DIR", td):
            idx = lib_idx.LibraryIndex()
            idx.set_items([{"path": lrc_path, "filename": "01. RapFast.lrc", "status": "Perlu Cek"}])
            idx.update_item_status(lrc_path, lrc_path, "GPU Aligned", has_backup=True)

            item = idx.all_items[0]
            assert item["status"] == "GPU Aligned"
            assert item["aligned_verified"] == "1"
            assert item["quality_bucket"] == "clean"

            # Re-evaluate via enrich_item_metadata -> MUST stay GPU Aligned (not downgraded to Perlu Cek)
            re_eval = lib_idx.enrich_item_metadata(dict(item), mode="lyrics")
            assert re_eval["status"] == "GPU Aligned", f"Status downgraded to {re_eval['status']}"
            assert re_eval["hallucination"] == "0"
            assert re_eval["quality_bucket"] == "clean"


def test_verified_status_survives_cache_reload():
    with tempfile.TemporaryDirectory() as td:
        lrc_path = os.path.join(td, "01. repaired.lrc")
        pathlib.Path(lrc_path).write_text(
            "[00:00.00] <00:00.00>Go <00:00.50>again\n",
            encoding="utf-8",
        )
        cache_file = os.path.join(td, "library_cache.json")
        with patch.object(lib_idx, "LIBRARY_CACHE_PATH", cache_file), patch.object(lib_idx, "CACHE_DIR", td):
            idx = lib_idx.LibraryIndex()
            idx.set_items([{"path": lrc_path, "filename": "01. repaired.lrc", "status": "Perlu Cek"}])
            idx.update_item_status(lrc_path, lrc_path, "GPU Aligned", has_backup=True, mode="lyrics")

            reloaded_cache = lib_idx.load_library_cache()
            cached = reloaded_cache[os.path.abspath(lrc_path)]
            assert cached["mode"] == "lyrics"
            assert cached["data"]["status"] == "GPU Aligned"
            assert cached["data"]["aligned_verified"] == "1"

            reloaded = lib_idx.enrich_item_metadata(
                {**idx.all_items[0], "status": cached["data"]["status"]},
                mode="lyrics",
            )
            assert reloaded["status"] == "GPU Aligned"


def test_duration_and_dynamic_button_formatters():
    assert fmt.format_duration_human(4193.5, "id") == "1j 09m 53d"
    assert fmt.format_duration_human(4193.5, "en") == "1h 09m 53s"
    assert fmt.format_duration_human(125, "id") == "2m 05d"
    assert fmt.format_duration_human(45, "en") == "45s"

    assert fmt.format_start_process_label(0, "id") == "Mulai Proses"
    assert fmt.format_start_process_label(1, "id") == "Mulai Proses (1 file)"
    assert fmt.format_start_process_label(12, "id") == "Mulai Proses (12 file)"
    assert fmt.format_start_process_label(0, "en") == "Start Process"
    assert fmt.format_start_process_label(1, "en") == "Start Process (1 file)"
    assert fmt.format_start_process_label(12, "en") == "Start Process (12 files)"


def test_diff_disk_cache_lru_limit():
    with tempfile.TemporaryDirectory() as td:
        dc = fmt.DiffDiskCache(cache_dir=td, max_entries=5)
        for i in range(8):
            dc.store(f"/tmp/track_{i}.lrc", f"before_{i}", f"after_{i}")
        json_files = [n for n in os.listdir(td) if n.endswith(".json")]
        assert len(json_files) == 5, f"Expected max 5 entries, got {len(json_files)}"
        assert dc.load("/tmp/track_7.lrc") == ("before_7", "after_7")


def test_ui_select_all_removed_and_target_only_i18n():
    assert set(i18n.TRANSLATIONS["id"].keys()) == set(i18n.TRANSLATIONS["en"].keys())
    for key in (
        "queue_summary_ctrl_a",
        "tgl_target_only",
        "tgl_target_only_tip",
        "hint_target_only",
        "summary_fallback_lines",
    ):
        assert key in i18n.TRANSLATIONS["id"] and key in i18n.TRANSLATIONS["en"]

    main_win_src = (ROOT / "ui" / "main_window.py").read_text(encoding="utf-8")
    assert "self.chk_select_all" not in main_win_src, "chk_select_all must be removed!"
    assert "ExtendedSelection" in main_win_src
    assert "self.toggle_target_only" in main_win_src
    assert "self._on_target_only_toggled" in main_win_src
    assert "self._on_bilingual_toggled" in main_win_src


def test_target_only_ass_vector_karaoke_and_order():
    class FakeTranslator:
        def translate_batch(self, texts, source_lang="auto", target_lang="id"):
            return [f"[ID] {t}" for t in texts]

    with tempfile.TemporaryDirectory() as td:
        ass_path = os.path.join(td, "sample.ass")
        ass_content = (
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            "Dialogue: 0,0:00:05.00,0:00:08.00,Default,,0,0,0,,{\\an8}こんにちは世界\n"
            "Dialogue: 1,0:00:01.00,0:00:04.00,Draw,,0,0,0,,{\\p1}m 0 0 l 100 0 100 100{\\p0}\n"
            "Dialogue: 0,0:00:09.00,0:00:12.00,OP,,0,0,0,,{\\pos(100,200)\\k20}君{\\k30}の{\\k40}名前\n"
        )
        with open(ass_path, "w", encoding="utf-8") as f:
            f.write(ass_content)

        stats = srt_mod.translate_subtitle_target_only(
            ass_path,
            FakeTranslator(),
            target_lang="id",
            source_lang="ja",
            create_backup=False,
        )
        assert stats["skipped_vector"] == 1
        assert stats["total_lines"] == 2
        assert stats["fallback_count"] == 0

        out = open(ass_path, "r", encoding="utf-8").read().splitlines()
        dlg_lines = [l for l in out if l.startswith("Dialogue:")]
        assert len(dlg_lines) == 3
        # Exact original order preserved (0:00:05 before 0:00:01!)
        assert "0:00:05.00" in dlg_lines[0] and "{\\an8}" in dlg_lines[0] and "[ID]" in dlg_lines[0]
        # Vector drawing untouched
        assert "{\\p1}m 0 0 l 100 0 100 100{\\p0}" in dlg_lines[1]
        # Karaoke translated as one sentence with \pos preserved and \k stripped
        assert "{\\pos(100,200)}" in dlg_lines[2] and "[ID]" in dlg_lines[2] and "\\k20" not in dlg_lines[2]


def test_target_only_existing_bilingual_srt_never_calls_api():
    class NoApiTranslator:
        def __init__(self):
            self.calls = 0

        def translate_batch(self, texts, source_lang="auto", target_lang="id"):
            self.calls += len(texts)
            return [f"SHOULD_NOT_TRANSLATE:{t}" for t in texts]

    with tempfile.TemporaryDirectory() as td:
        srt_path = os.path.join(td, "bilingual.srt")
        srt_path_obj = pathlib.Path(srt_path)
        srt_path_obj.write_text(
            "1\n"
            "00:00:01,000 --> 00:00:03,000\n"
            "大学を出て一応大手と言われるゼネコンに入社し\n"
            "(Setelah lulus universitas, saya bergabung dengan kontraktor umum)\n",
            encoding="utf-8",
        )

        translator = NoApiTranslator()
        stats = srt_mod.translate_subtitle_target_only(
            srt_path,
            translator,
            target_lang="id",
            source_lang="ja",
            create_backup=False,
        )

        assert translator.calls == 0
        assert stats["fallback_count"] == 0
        out = srt_path_obj.read_text(encoding="utf-8")
        assert "大学を出て" not in out
        assert "Setelah lulus universitas" in out
        assert "(Setelah lulus universitas" not in out


def test_target_only_existing_wrapped_bilingual_srt_never_calls_api():
    class NoApiTranslator:
        def __init__(self):
            self.calls = 0

        def translate_batch(self, texts, source_lang="auto", target_lang="id"):
            self.calls += len(texts)
            return [f"SHOULD_NOT_TRANSLATE:{t}" for t in texts]

    with tempfile.TemporaryDirectory() as td:
        srt_path = pathlib.Path(td) / "bilingual-wrapped.srt"
        srt_path.write_text(
            "1\n"
            "00:00:01,000 --> 00:00:03,000\n"
            "大学を出て一応大手と言われるゼネコンに入社し\n"
            "大学を出て一応大手と言われるゼネコンに入社し\n"
            "(Setelah lulus universitas, saya bergabung dengan\n"
            "kontraktor umum.)\n",
            encoding="utf-8",
        )

        translator = NoApiTranslator()
        stats = srt_mod.translate_subtitle_target_only(
            str(srt_path),
            translator,
            target_lang="id",
            source_lang="ja",
            create_backup=False,
        )

        assert translator.calls == 0
        assert stats["fallback_count"] == 0
        out = srt_path.read_text(encoding="utf-8")
        assert "大学を出て" not in out
        assert "Setelah lulus universitas" in out
        assert "kontraktor umum." in out
        assert out.count("大学を出て") == 0


def test_bilingual_cleanup_preserves_single_language_sdh_parentheses():
    sdh = "(sighs)"
    assert srt_mod.strip_existing_bilingual_source(
        f"Hello world\n{sdh}",
        target_lang="id",
        is_ass=False,
    ) == f"Hello world\n{sdh}"

    japanese_pair = "日本語の台詞\n(Setelah lulus universitas)"
    assert srt_mod.strip_existing_bilingual_source(
        japanese_pair,
        target_lang="id",
        is_ass=False,
    ) == "Setelah lulus universitas"


def test_bilingual_cleanup_handles_wrapped_translation_lines():
    wrapped_srt = (
        "大学を出て一応大手と言われるゼネコンに入社し\n"
        "大学を出て一応大手と言われるゼネコンに入社し\n"
        "(Setelah lulus universitas, saya bergabung dengan\n"
        "kontraktor umum.)"
    )
    assert srt_mod.strip_existing_bilingual_source(
        wrapped_srt,
        target_lang="id",
        is_ass=False,
    ) == "Setelah lulus universitas, saya bergabung dengan\nkontraktor umum."

    wrapped_ass = (
        r"{\pos(100,200)}大学を出て一応大手と言われるゼネコンに入社し"
        r"\N(Setelah lulus universitas,\Nkontraktor umum.)"
    )
    assert srt_mod.strip_existing_bilingual_source(
        wrapped_ass,
        target_lang="id",
        is_ass=True,
    ) == r"Setelah lulus universitas,\Nkontraktor umum."


def test_target_only_srt_html_two_speaker_and_api_fallback():
    class FlakyTranslator:
        def translate_batch(self, texts, source_lang="auto", target_lang="id"):
            out = []
            for t in texts:
                if "FAIL" in t:
                    out.append("")  # simulate empty/failed API response
                else:
                    out.append(f"TR:{t}")
            return out

    with tempfile.TemporaryDirectory() as td:
        srt_path = os.path.join(td, "movie.srt")
        srt_content = (
            "1\n"
            "00:00:01,000 --> 00:00:03,000\n"
            '<i>Hello world</i>\n'
            "\n"
            "2\n"
            "00:00:04,000 --> 00:00:06,000\n"
            "- Wait!\n"
            "- No! (FAIL)\n"
        )
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write(srt_content)

        stats = srt_mod.translate_subtitle_target_only(
            srt_path,
            FlakyTranslator(),
            target_lang="id",
            source_lang="en",
            create_backup=False,
        )
        assert stats["total_lines"] == 2
        assert stats["fallback_count"] == 1

        out = open(srt_path, "r", encoding="utf-8").read()
        assert "<i>" in out and "</i>" in out
        assert "TR:" in out
        # Fallback preserved original text (NOT empty!)
        assert "- Wait!\n- No! (FAIL)" in out


def _sample_child_task(payload, event_q):
    event_q.put({"type": "progress", "val": 50})
    return {"echo": payload["msg"], "ok": True}


def test_subprocess_spawn_runner():
    events = []
    res = sub_run.run_in_spawn_subprocess(
        _sample_child_task,
        {"msg": "synclingo"},
        on_event=events.append,
    )
    assert res["type"] == "done"
    assert res["result"] == {"echo": "synclingo", "ok": True}
    assert any(e.get("val") == 50 for e in events)


if __name__ == "__main__":
    test_aligned_verified_locks_gpu_aligned_status()
    test_duration_and_dynamic_button_formatters()
    test_diff_disk_cache_lru_limit()
    test_ui_select_all_removed_and_target_only_i18n()
    test_target_only_ass_vector_karaoke_and_order()
    test_target_only_srt_html_two_speaker_and_api_fallback()
    test_subprocess_spawn_runner()
    print("[OK] All 7 v4 upgrade verification tests passed.")
