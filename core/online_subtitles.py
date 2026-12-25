"""
Pencari subtitle online gratis (OpenSubtitles REST API v1) untuk film & anime
dengan:
- Perhitungan hash file OpenSubtitles (OSDB 64KB awal + 64KB akhir)
- Parser nama file film, serial TV (SxxExx), dan anime ([Group] Judul BD - 01)
- Circuit Breaker otomatis + cache negatif JSON
- Penyimpanan atomik UTF-8 tanpa BOM lewat BackupManager

Bersifat opsional & offline-first: bila tidak ada API key gratis pengguna
(atau internet putus / tidak ketemu), caller otomatis lanjut ke ekstraksi
subtitle internal atau ffmpeg + faster-whisper.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import struct
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .backup_manager import BackupManager

OPENSUBTITLES_BASE_URL = "https://api.opensubtitles.com/api/v1"
DEFAULT_USER_AGENT = "SyncLingo v1.0"

CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".config", "synclingo")
DEFAULT_NEG_CACHE_PATH = os.path.join(CONFIG_DIR, "opensubtitles_negative_cache.json")

_GROUP_TAG_RE = re.compile(r"\[[^\]]*\]|\([^\)]*(?:1080p|720p|480p|2160p|4k|x264|x265|hevc|av1|aac|flac|10bit|8bit|bd|bluray|web-?dl|webrip|sub|dual|audio)[^\)]*\)", re.IGNORECASE)
_SXXEXX_RE = re.compile(r"\bS(\d{1,2})[\s._-]*E(\d{1,3})\b", re.IGNORECASE)
_NXNN_RE = re.compile(r"\b(\d{1,2})x(\d{1,3})\b", re.IGNORECASE)
_EP_WORD_RE = re.compile(r"\b(?:EP|Episode)[\s._-]*(\d{1,3})\b", re.IGNORECASE)
_DASH_EP_RE = re.compile(r"[\s._-]+(\d{1,3})(?:v\d+)?(?:\s*(?:END|FINAL))?\s*$", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_RELEASE_NOISE_RE = re.compile(
    r"\b(?:2160p|1080p|720p|480p|4k|uhd|hdr10?|bdrip|bd|blu-?ray|web-?dl|webrip|hdtv|"
    r"dvdrip|remux|x264|x265|h\.?264|h\.?265|hevc|av1|aac|ac3|eac3|dts(?:-hd)?|flac|"
    r"10bit|8bit|dual[\s._-]?audio|multi[\s._-]?sub|sub[\s._-]?indo|softsub|hardsub|"
    r"v\d|batch|uncensored|extended|director'?s[\s._-]?cut|remastered)\b",
    re.IGNORECASE,
)
_MULTISPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class VideoQuery:
    title: str
    media_type: str = "movie"  # "movie" | "episode"
    year: Optional[int] = None
    season: Optional[int] = None
    episode: Optional[int] = None
    moviehash: str = ""
    languages: str = "id,en"
    duration_sec: float = 0.0

    def cache_key(self) -> str:
        if self.moviehash:
            return f"hash:{self.moviehash}|{self.languages}"
        return (
            f"{self.media_type}|{self.title.lower().strip()}|{self.year or 0}|"
            f"{self.season or 0}|{self.episode or 0}|{self.languages}"
        )


@dataclass(frozen=True)
class SubtitleMatch:
    file_id: int
    language: str
    release: str
    filename: str
    fps: float = 0.0
    from_hash: bool = False
    download_count: int = 0


def parse_video_filename(video_path: str, languages: str = "id,en") -> VideoQuery:
    """Mengurai nama file film, serial TV, atau rilisan anime menjadi VideoQuery bersih."""
    stem = Path(video_path).stem
    text = _GROUP_TAG_RE.sub(" ", stem)
    text = text.replace("_", " ").replace(".", " ")

    media_type = "movie"
    season: Optional[int] = None
    episode: Optional[int] = None
    year: Optional[int] = None

    m_se = _SXXEXX_RE.search(text)
    if m_se:
        media_type = "episode"
        season = int(m_se.group(1))
        episode = int(m_se.group(2))
        text = text[: m_se.start()]
    else:
        m_nx = _NXNN_RE.search(text)
        if m_nx:
            media_type = "episode"
            season = int(m_nx.group(1))
            episode = int(m_nx.group(2))
            text = text[: m_nx.start()]
        else:
            m_ep = _EP_WORD_RE.search(text)
            if m_ep:
                media_type = "episode"
                season = 1
                episode = int(m_ep.group(1))
                text = text[: m_ep.start()]

    text = _RELEASE_NOISE_RE.sub(" ", text)
    text = _MULTISPACE_RE.sub(" ", text).strip(" -–—")

    if media_type == "movie":
        m_dash = _DASH_EP_RE.search(text)
        if m_dash:
            num = int(m_dash.group(1))
            if 1 <= num <= 200 and not (1900 <= num <= 2099):
                prefix = text[: m_dash.start()].strip(" -–—")
                if len(prefix) >= 2:
                    media_type = "episode"
                    season = 1
                    episode = num
                    text = prefix

    m_year = _YEAR_RE.search(text)
    if m_year and media_type == "movie":
        year = int(m_year.group(1))
        before = text[: m_year.start()].strip(" -–—(")
        if before:
            text = before

    clean_title = _MULTISPACE_RE.sub(" ", text).strip(" -–—()[]")
    return VideoQuery(
        title=clean_title or stem,
        media_type=media_type,
        year=year,
        season=season,
        episode=episode,
        languages=languages,
    )


def compute_opensubtitles_hash(video_path: str) -> str:
    """Menghitung hash 64-bit OpenSubtitles (OSDB) dari ukuran file + 64KB awal/akhir."""
    block_size = 65536
    longlong_fmt = "<q"
    bytesize = struct.calcsize(longlong_fmt)
    try:
        filesize = os.path.getsize(video_path)
        if filesize < block_size * 2:
            return ""
        file_hash = filesize
        with open(video_path, "rb") as f:
            for _ in range(block_size // bytesize):
                buf = f.read(bytesize)
                (l_value,) = struct.unpack(longlong_fmt, buf)
                file_hash = (file_hash + l_value) & 0xFFFFFFFFFFFFFFFF
            f.seek(max(0, filesize - block_size), os.SEEK_SET)
            for _ in range(block_size // bytesize):
                buf = f.read(bytesize)
                (l_value,) = struct.unpack(longlong_fmt, buf)
                file_hash = (file_hash + l_value) & 0xFFFFFFFFFFFFFFFF
        return f"{file_hash:016x}"
    except OSError:
        return ""


class OpenSubtitlesClient:
    """
    Klien OpenSubtitles REST API v1 (akun & API key gratis untuk pengguna).
    Bila api_key kosong, pencarian dilewati secara aman agar alur tetap offline-first.
    """

    def __init__(
        self,
        api_key: str = "",
        base_url: str = OPENSUBTITLES_BASE_URL,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout_sec: float = 8.0,
        max_consecutive_failures: int = 3,
        cooldown_sec: float = 90.0,
        negative_cache_ttl_sec: float = 7 * 86400.0,
        negative_cache_path: Optional[str] = None,
        http_request: Optional[Callable[[str, str, Dict[str, str], Optional[bytes], float], Tuple[int, bytes]]] = None,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.api_key = (api_key or os.environ.get("OPENSUBTITLES_API_KEY", "")).strip()
        self.base_url = base_url.rstrip("/")
        self.user_agent = user_agent
        self.timeout_sec = timeout_sec
        self.max_consecutive_failures = max_consecutive_failures
        self.cooldown_sec = cooldown_sec
        self.negative_cache_ttl_sec = negative_cache_ttl_sec
        self.negative_cache_path = negative_cache_path
        self._http_request = http_request or self._default_http_request
        self._log = log_fn or (lambda _msg: None)

        self._lock = threading.RLock()
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0
        self._warned_no_key = False
        self._neg_cache: Dict[str, float] = {}
        self._load_negative_cache()

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _load_negative_cache(self) -> None:
        if not self.negative_cache_path or not os.path.isfile(self.negative_cache_path):
            return
        try:
            with open(self.negative_cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                now = time.time()
                self._neg_cache = {
                    str(k): float(v)
                    for k, v in data.items()
                    if isinstance(v, (int, float)) and (now - float(v)) < self.negative_cache_ttl_sec
                }
        except Exception:
            self._neg_cache = {}

    def _save_negative_cache(self) -> None:
        if not self.negative_cache_path:
            return
        try:
            os.makedirs(os.path.dirname(self.negative_cache_path), exist_ok=True)
            tmp_path = f"{self.negative_cache_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self._neg_cache, f, ensure_ascii=False)
            os.replace(tmp_path, self.negative_cache_path)
        except Exception:
            pass

    @staticmethod
    def _default_http_request(
        method: str,
        url: str,
        headers: Dict[str, str],
        body: Optional[bytes],
        timeout_sec: float,
    ) -> Tuple[int, bytes]:
        req = Request(url, data=body, headers=headers, method=method)
        try:
            with urlopen(req, timeout=timeout_sec) as resp:
                return int(getattr(resp, "status", 200)), resp.read()
        except HTTPError as exc:
            return int(exc.code), b""
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(str(exc)) from exc

    def _headers(self, json_body: bool = False) -> Dict[str, str]:
        hdrs = {
            "Api-Key": self.api_key,
            "User-Agent": self.user_agent,
            "Accept": "application/json",
        }
        if json_body:
            hdrs["Content-Type"] = "application/json"
        return hdrs

    def is_circuit_open(self) -> bool:
        with self._lock:
            return time.monotonic() < self._circuit_open_until

    def _record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0

    def _record_failure(self, reason: str) -> None:
        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.max_consecutive_failures:
                self._circuit_open_until = time.monotonic() + self.cooldown_sec
                self._log(
                    f"[OPENSUBTITLES] Circuit breaker aktif selama {int(self.cooldown_sec)} dtk ({reason})."
                )

    def _is_negatively_cached(self, key: str) -> bool:
        with self._lock:
            ts = self._neg_cache.get(key)
            if ts is None:
                return False
            if (time.time() - ts) >= self.negative_cache_ttl_sec:
                self._neg_cache.pop(key, None)
                return False
            return True

    def _mark_not_found(self, key: str) -> None:
        with self._lock:
            self._neg_cache[key] = time.time()
            self._save_negative_cache()

    def _pick_best_result(
        self,
        payload: object,
        preferred_langs: List[str],
        duration_sec: float = 0.0,
        duration_tolerance_sec: float = 3.0,
    ) -> Optional[SubtitleMatch]:
        if not isinstance(payload, dict):
            return None
        items = payload.get("data")
        if not isinstance(items, list):
            return None

        best: Optional[Tuple[Tuple[int, int, int], SubtitleMatch]] = None
        for entry in items:
            if not isinstance(entry, dict):
                continue
            attrs = entry.get("attributes") or {}
            files = attrs.get("files") or []
            if not isinstance(files, list) or not files:
                continue
            first_file = files[0] or {}
            file_id = int(first_file.get("file_id") or 0)
            if file_id <= 0:
                continue
            cand_dur = float(attrs.get("duration") or attrs.get("runtime") or 0.0)
            if duration_sec > 0 and cand_dur > 0 and abs(cand_dur - duration_sec) > duration_tolerance_sec:
                continue
            lang = str(attrs.get("language") or "").lower()
            from_hash = bool(attrs.get("moviehash_match"))
            dl_count = int(attrs.get("download_count") or 0)
            lang_rank = (
                len(preferred_langs) - preferred_langs.index(lang)
                if lang in preferred_langs
                else 0
            )
            score_key = (1 if from_hash else 0, lang_rank, dl_count)
            match = SubtitleMatch(
                file_id=file_id,
                language=lang,
                release=str(attrs.get("release") or ""),
                filename=str(first_file.get("file_name") or ""),
                fps=float(attrs.get("fps") or 0.0),
                from_hash=from_hash,
                download_count=dl_count,
            )
            if best is None or score_key > best[0]:
                best = (score_key, match)
        return best[1] if best is not None else None

    def search_for_query(
        self,
        query: VideoQuery,
        use_negative_cache: bool = True,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> Optional[SubtitleMatch]:
        """Mencari subtitle di OpenSubtitles (prioritas hash -> judul + tahun/episode)."""
        if not self.is_configured():
            if not self._warned_no_key:
                self._warned_no_key = True
                self._log(
                    "[OPENSUBTITLES] API key gratis belum diisi (OPENSUBTITLES_API_KEY / ui_config.json). Melanjutkan offline."
                )
            return None
        if self.is_circuit_open() or (stop_check and stop_check()):
            return None

        cache_key = query.cache_key()
        if use_negative_cache and self._is_negatively_cached(cache_key):
            return None

        preferred = [x.strip().lower() for x in query.languages.split(",") if x.strip()]
        attempts: List[Dict[str, object]] = []
        # Tahap 1: hash OSDB saja (paling presisi secara timing)
        if query.moviehash:
            attempts.append({"languages": query.languages, "moviehash": query.moviehash})
        # Tahap 2: fallback judul + tahun/season/episode tanpa hash
        if query.title:
            q_params: Dict[str, object] = {"languages": query.languages, "query": query.title}
            if query.media_type == "episode":
                q_params["type"] = "episode"
                if query.season:
                    q_params["season_number"] = query.season
                if query.episode:
                    q_params["episode_number"] = query.episode
            else:
                q_params["type"] = "movie"
                if query.year:
                    q_params["year"] = query.year
            attempts.append(q_params)

        if not attempts:
            return None

        saw_terminal_ok = False
        for params in attempts:
            if self.is_circuit_open() or (stop_check and stop_check()):
                return None
            url = f"{self.base_url}/subtitles?{urlencode(params)}"
            try:
                status, raw = self._http_request("GET", url, self._headers(), None, self.timeout_sec)
            except Exception as exc:
                self._record_failure(str(exc))
                return None

            if status == 200:
                self._record_success()
                saw_terminal_ok = True
                try:
                    payload = json.loads(raw.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                match = self._pick_best_result(payload, preferred, duration_sec=query.duration_sec)
                if match is not None:
                    return match
                continue

            if status == 404:
                self._record_success()
                saw_terminal_ok = True
                continue

            if status in (401, 403, 429, 500, 502, 503, 504):
                self._record_failure(f"HTTP {status}")
                return None

        if saw_terminal_ok and use_negative_cache and not self.is_circuit_open():
            self._mark_not_found(cache_key)
        return None

    def download_subtitle_text(self, file_id: int) -> Optional[str]:
        """Meminta link unduhan resmi & mengambil teks subtitle UTF-8 bersih."""
        if not self.is_configured() or self.is_circuit_open() or file_id <= 0:
            return None
        url = f"{self.base_url}/download"
        body = json.dumps({"file_id": file_id}).encode("utf-8")
        try:
            status, raw = self._http_request("POST", url, self._headers(json_body=True), body, self.timeout_sec)
        except Exception as exc:
            self._record_failure(str(exc))
            return None

        if status != 200:
            if status in (401, 403, 429, 500, 502, 503, 504):
                self._record_failure(f"HTTP {status}")
            return None

        self._record_success()
        try:
            info = json.loads(raw.decode("utf-8", errors="replace"))
            link = str(info.get("link") or "").strip()
        except Exception:
            return None
        if not link:
            return None

        try:
            dl_status, dl_bytes = self._http_request("GET", link, {"User-Agent": self.user_agent}, None, self.timeout_sec)
        except Exception as exc:
            self._record_failure(str(exc))
            return None
        if dl_status != 200 or not dl_bytes:
            return None
        text = dl_bytes.decode("utf-8-sig", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        return text if text.strip() else None

    def fetch_and_save_for_video(
        self,
        video_path: str,
        output_path: str,
        backup_manager: BackupManager,
        base_folder: str,
        languages: str = "id,en",
        create_backup: bool = True,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> Optional[str]:
        """Mencari, mengunduh, dan menyimpan subtitle .srt secara atomik (UTF-8 tanpa BOM)."""
        if not self.is_configured() or self.is_circuit_open():
            return None
        query = parse_video_filename(video_path, languages=languages)
        moviehash = compute_opensubtitles_hash(video_path)
        if moviehash:
            query = VideoQuery(
                title=query.title,
                media_type=query.media_type,
                year=query.year,
                season=query.season,
                episode=query.episode,
                moviehash=moviehash,
                languages=query.languages,
            )
        match = self.search_for_query(query, stop_check=stop_check)
        if match is None or (stop_check and stop_check()):
            return None
        text = self.download_subtitle_text(match.file_id)
        if not text:
            return None
        target = output_path or (os.path.splitext(video_path)[0] + ".srt")
        backup_manager.atomic_write_lines(
            target,
            [ln + "\n" for ln in text.splitlines()],
            encoding="utf-8",
            base_folder=base_folder,
            create_backup=create_backup,
        )
        self._log(
            f"[OPENSUBTITLES OK] {os.path.basename(video_path)} -> {match.language} ({'hash' if match.from_hash else 'query'})"
        )
        return target
