import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.backup_manager import BackupManager
from core.online_subtitles import (
    OpenSubtitlesClient,
    VideoQuery,
    compute_opensubtitles_hash,
    parse_video_filename,
)


def test_parse_video_filename_movie_tv_anime():
    q_movie = parse_video_filename("/movies/Interstellar.2014.1080p.BluRay.x265.mkv")
    assert q_movie.media_type == "movie"
    assert q_movie.title == "Interstellar"
    assert q_movie.year == 2014

    q_tv = parse_video_filename("/tv/Breaking.Bad.S02E05.720p.WEB-DL.mkv")
    assert q_tv.media_type == "episode"
    assert q_tv.title == "Breaking Bad"
    assert q_tv.season == 2
    assert q_tv.episode == 5

    q_anime = parse_video_filename("/anime/[Kusonime] Tensei shitara Slime Datta Ken BD - 01 .mkv")
    assert q_anime.media_type == "episode"
    assert q_anime.title == "Tensei shitara Slime Datta Ken"
    assert q_anime.season == 1
    assert q_anime.episode == 1


def test_opensubtitles_hash_deterministic(tmp_path):
    small = tmp_path / "tiny.mkv"
    small.write_bytes(b"abc")
    assert compute_opensubtitles_hash(str(small)) == ""

    video = tmp_path / "sample.mkv"
    video.write_bytes(b"\x01\x02\x03\x04" * 40000)
    h1 = compute_opensubtitles_hash(str(video))
    h2 = compute_opensubtitles_hash(str(video))
    assert len(h1) == 16
    assert h1 == h2


def test_no_api_key_graceful_noop(tmp_path):
    called = {"n": 0}

    def fake_req(*_args):
        called["n"] += 1
        return 200, b"{}"

    client = OpenSubtitlesClient(api_key="", http_request=fake_req)
    assert client.is_configured() is False
    video = tmp_path / "Demo.2024.mkv"
    video.write_bytes(b"\x00" * 10)
    bak = BackupManager(str(tmp_path / ".bak"))
    assert client.fetch_and_save_for_video(str(video), "", bak, str(tmp_path)) is None
    assert called["n"] == 0


def test_search_prefers_hash_and_saves_utf8_no_bom(tmp_path):
    video = tmp_path / "Interstellar.2014.1080p.mkv"
    video.write_bytes(b"\x00" * 150000)
    out_srt = tmp_path / "Interstellar.2014.1080p.srt"

    def fake_req(method, url, _headers, _body, _timeout):
        if method == "GET" and "/subtitles?" in url:
            payload = {
                "data": [
                    {
                        "attributes": {
                            "language": "en",
                            "release": "Other",
                            "moviehash_match": False,
                            "download_count": 9000,
                            "files": [{"file_id": 11, "file_name": "other.srt"}],
                        }
                    },
                    {
                        "attributes": {
                            "language": "id",
                            "release": "Exact",
                            "moviehash_match": True,
                            "download_count": 100,
                            "files": [{"file_id": 22, "file_name": "exact.srt"}],
                        }
                    },
                ]
            }
            return 200, json.dumps(payload).encode("utf-8")
        if method == "POST" and url.endswith("/download"):
            return 200, json.dumps({"link": "https://dl.example/sub.srt"}).encode("utf-8")
        if method == "GET" and url == "https://dl.example/sub.srt":
            return 200, "\ufeff1\r\n00:00:01,000 --> 00:00:03,000\r\nHalo dunia\r\n".encode("utf-8")
        return 404, b""

    client = OpenSubtitlesClient(api_key="free-test-key", http_request=fake_req)
    bak = BackupManager(str(tmp_path / ".bak"))
    saved = client.fetch_and_save_for_video(str(video), str(out_srt), bak, str(tmp_path), create_backup=False)
    assert saved == str(out_srt)
    raw = out_srt.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert "Halo dunia" in raw.decode("utf-8")
    assert "\r" not in raw.decode("utf-8")


def test_circuit_breaker_and_negative_cache(tmp_path):
    hits = {"n": 0}

    def fail_429(*_args):
        hits["n"] += 1
        return 429, b""

    c1 = OpenSubtitlesClient(
        api_key="free-key",
        http_request=fail_429,
        max_consecutive_failures=2,
        cooldown_sec=60.0,
    )
    q = VideoQuery(title="Film A", media_type="movie", year=2022)
    assert c1.search_for_query(q) is None
    assert c1.search_for_query(VideoQuery(title="Film A2", media_type="movie", year=2023)) is None
    assert c1.is_circuit_open() is True
    before = hits["n"]
    assert c1.search_for_query(VideoQuery(title="Film B", media_type="movie")) is None
    assert hits["n"] == before

    nf_hits = {"n": 0}

    def not_found(*_args):
        nf_hits["n"] += 1
        return 200, json.dumps({"data": []}).encode("utf-8")

    c2 = OpenSubtitlesClient(
        api_key="free-key",
        http_request=not_found,
        negative_cache_path=str(tmp_path / "os_neg.json"),
    )
    q2 = VideoQuery(title="Rare Anime", media_type="episode", season=1, episode=1)
    assert c2.search_for_query(q2) is None
    first = nf_hits["n"]
    assert first == 1
    assert c2.search_for_query(q2) is None
    assert nf_hits["n"] == first


def test_two_stage_moviehash_then_query_fallback():
    seen_urls = []

    def fake_req(method, url, _headers, _body, _timeout):
        if method == "GET" and "/subtitles?" in url:
            seen_urls.append(url)
            if "moviehash=" in url:
                # Stage 1: hash alone returns empty
                return 200, json.dumps({"data": []}).encode("utf-8")
            # Stage 2: fallback query without moviehash succeeds
            assert "moviehash=" not in url
            assert "query=Inception" in url
            return 200, json.dumps({
                "data": [{
                    "attributes": {
                        "language": "id",
                        "release": "Fallback Release",
                        "moviehash_match": False,
                        "download_count": 500,
                        "files": [{"file_id": 77, "file_name": "inception.id.srt"}],
                    }
                }]
            }).encode("utf-8")
        return 404, b""

    client = OpenSubtitlesClient(api_key="free-key", http_request=fake_req)
    q = VideoQuery(title="Inception", media_type="movie", year=2010, moviehash="0123456789abcdef")
    match = client.search_for_query(q)
    assert match is not None
    assert match.file_id == 77
    assert len(seen_urls) == 2
    assert "moviehash=0123456789abcdef" in seen_urls[0]
    assert "query=Inception" not in seen_urls[0]
    assert "moviehash=" not in seen_urls[1]
    assert "query=Inception" in seen_urls[1]
