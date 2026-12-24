from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.backup_manager import BackupManager
from core.online_lyrics import (
    LRCLibClient,
    TrackQuery,
    build_query_variants,
    clean_title_text,
    sanitize_lrc_text,
)


def test_clean_title_and_variants():
    assert clean_title_text("01. Artist - Song Name (Official Audio) [FLAC]") == "Artist - Song Name"
    assert clean_title_text("Track (Slowed + Reverb) (feat. Guest)", strip_feat=True) == "Track"
    variants = build_query_variants(
        TrackQuery(artist="Imagine Dragons", title="Follow You (feat. Someone) [FLAC]", duration_sec=175.0)
    )
    assert len(variants) >= 2
    assert variants[0].artist == "Imagine Dragons"
    assert variants[1].title == "Follow You"


def test_exact_get_match_and_sanitize():
    calls = []

    def fake_get(url, headers, timeout):
        calls.append((url, headers))
        assert "User-Agent" in headers
        return 200, {
            "trackName": "THE SHADE",
            "artistName": "Rex Orange County",
            "duration": 182.0,
            "syncedLyrics": "\ufeff[00:17.10] I was closin' all the blinds\u200b\r\n[00:25.12] <00:25.12>Stayin' by your side\n",
            "plainLyrics": "I was closin' all the blinds",
        }

    client = LRCLibClient(http_get_json=fake_get)
    match = client.fetch_for_query(
        TrackQuery(artist="Rex Orange County", title="THE SHADE", duration_sec=181.2)
    )
    assert match is not None
    assert match.kind == "synced"
    assert match.source == "lrclib_get"
    assert "\ufeff" not in match.synced_lyrics
    assert "\u200b" not in match.synced_lyrics
    assert "<00:25.12>" not in match.synced_lyrics
    assert len(calls) == 1


def test_search_fallback_prefers_synced_and_checks_duration():
    def fake_get(url, _headers, _timeout):
        if "/get?" in url:
            return 404, None
        return 200, [
            # Wrong duration (extended mix)
            {
                "trackName": "Runaway",
                "artistName": "Galantis",
                "duration": 290.0,
                "syncedLyrics": "[00:01.00] Extended wrong",
            },
            # Correct duration, plain only
            {
                "trackName": "Runaway",
                "artistName": "Galantis",
                "duration": 227.0,
                "plainLyrics": "I wanna run away",
            },
            # Correct duration, synced
            {
                "trackName": "Runaway",
                "artistName": "Galantis",
                "duration": 226.5,
                "syncedLyrics": "[00:05.00] I wanna run away",
            },
        ]

    client = LRCLibClient(http_get_json=fake_get)
    match = client.fetch_for_query(TrackQuery(artist="Galantis", title="Runaway", duration_sec=227.0))
    assert match is not None
    assert match.kind == "synced"
    assert match.source == "lrclib_search"
    assert "I wanna run away" in match.synced_lyrics


def test_plain_lyrics_returned_for_stable_ts_fallback():
    def fake_get(url, _headers, _timeout):
        if "/get?" in url:
            return 404, None
        return 200, [
            {
                "trackName": "Deep Song",
                "artistName": "Artist X",
                "duration": 200.0,
                "plainLyrics": "Line one\nLine two",
            }
        ]

    client = LRCLibClient(http_get_json=fake_get)
    match = client.fetch_for_query(TrackQuery(artist="Artist X", title="Deep Song", duration_sec=200.0))
    assert match is not None
    assert match.kind == "plain"
    assert match.plain_lyrics == "Line one\nLine two"


def test_circuit_breaker_and_negative_cache(tmp_path):
    hit_count = {"n": 0}

    def fail_429(_url, _headers, _timeout):
        hit_count["n"] += 1
        return 429, None

    client = LRCLibClient(http_get_json=fail_429, max_consecutive_failures=2, cooldown_sec=60.0)
    assert client.fetch_for_query(TrackQuery(artist="A", title="B", duration_sec=100.0)) is None
    assert client.is_circuit_open() is True
    before = hit_count["n"]
    assert client.fetch_for_query(TrackQuery(artist="C", title="D", duration_sec=100.0)) is None
    assert hit_count["n"] == before

    # Negative cache check
    search_hits = {"n": 0}

    def not_found(_url, _headers, _timeout):
        search_hits["n"] += 1
        return 404, None

    cache_file = tmp_path / "neg.json"
    c2 = LRCLibClient(http_get_json=not_found, negative_cache_path=str(cache_file))
    q = TrackQuery(artist="Unknown", title="Track", duration_sec=150.0)
    assert c2.fetch_for_query(q) is None
    first_hits = search_hits["n"]
    assert first_hits > 0
    assert c2.fetch_for_query(q) is None
    assert search_hits["n"] == first_hits


def test_save_synced_match_utf8_no_bom(tmp_path):
    audio = tmp_path / "01. Demo.flac"
    audio.write_bytes(b"fake")
    bak_mgr = BackupManager(str(tmp_path / ".backup"))
    client = LRCLibClient(http_get_json=lambda *_a: (200, {
        "trackName": "Demo",
        "artistName": "Tester",
        "duration": 100.0,
        "syncedLyrics": "[00:01.00] Hello world\n",
    }))
    match = client.fetch_for_query(TrackQuery(artist="Tester", title="Demo", duration_sec=100.0))
    assert match is not None
    saved = client.save_synced_match(str(audio), match, bak_mgr, str(tmp_path), create_backup=False)
    assert saved is not None
    raw = Path(saved).read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert raw.decode("utf-8") == "[00:01.00] Hello world\n"
    assert sanitize_lrc_text("\ufeff[00:01.00] Hi\u200b\r\n") == "[00:01.00] Hi\n"


def test_save_synced_match_custom_output_path(tmp_path):
    audio = tmp_path / "02. Custom.flac"
    audio.write_bytes(b"fake")
    custom_out = tmp_path / "sub_dir" / "Custom.id.lrc"
    custom_out.parent.mkdir(parents=True, exist_ok=True)
    bak_mgr = BackupManager(str(tmp_path / ".backup"))
    client = LRCLibClient(http_get_json=lambda *_a: (200, {
        "trackName": "Custom",
        "artistName": "Tester",
        "duration": 100.0,
        "syncedLyrics": "[00:02.00] Custom target\n",
    }))
    match = client.fetch_for_query(TrackQuery(artist="Tester", title="Custom", duration_sec=100.0))
    assert match is not None
    saved = client.save_synced_match(
        str(audio), match, bak_mgr, str(tmp_path), create_backup=False, output_path=str(custom_out)
    )
    assert saved == str(custom_out)
    assert custom_out.read_text(encoding="utf-8") == "[00:02.00] Custom target\n"
    assert not (tmp_path / "02. Custom.lrc").exists()
