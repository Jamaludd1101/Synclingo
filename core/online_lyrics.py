"""
Pencari lirik online (LRCLIB) dengan Circuit Breaker, cache negatif,
pembersihan nama file/tag otomatis, dan pencocokan toleransi durasi.

Prioritas hasil:
1. syncedLyrics (.lrc tersinkronisasi) -> langsung disimpan & dirapikan
2. plainLyrics (teks lirik polos) -> siap dikirim ke stable-ts Forced Alignment
3. Tidak ditemukan -> caller fallback ke ffmpeg + faster-whisper
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

try:
    from mutagen import File as MutagenFile  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    MutagenFile = None  # type: ignore[assignment]

from .backup_manager import BackupManager
from .lrc_engine import LINE_PATTERN, WORD_TS_PATTERN

LRCLIB_BASE_URL = "https://lrclib.net/api"
DEFAULT_USER_AGENT = "SyncLingo/1.0 (https://github.com/synclingo)"

# Pola sampah umum pada nama file musik
_TRACK_PREFIX_RE = re.compile(r"^\s*\d{1,3}\s*[-._)]\s*")
_BRACKET_NOISE_RE = re.compile(
    r"[\(\[]\s*(?:"
    r"official(?:\s+(?:music|lyric|lyrics|audio|video))*"
    r"|music\s+video|lyric(?:s)?(?:\s+video)?|audio|visualizer"
    r"|flac|mp3|wav|m4a|opus|ogg|24bit|16bit|hi[- ]?res|lossless|web|cd"
    r"|slowed(?:\s*\+?\s*reverb)?|sped\s+up|nightcore|instrumental|karaoke"
    r"|explicit|clean|radio\s+edit|remaster(?:ed)?(?:\s+\d{4})?"
    r"|bonus\s+track|album\s+version|original\s+mix"
    r")\s*[\)\]]",
    re.IGNORECASE,
)
_FEAT_RE = re.compile(r"\s*[\(\[]?\b(?:feat|ft|featuring)\.?\s+[^)\]]+[\)\]]?", re.IGNORECASE)
_MULTISPACE_RE = re.compile(r"\s+")

CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".config", "synclingo")
DEFAULT_NEG_CACHE_PATH = os.path.join(CONFIG_DIR, "lrclib_negative_cache.json")


@dataclass(frozen=True)
class TrackQuery:
    artist: str
    title: str
    album: str = ""
    duration_sec: float = 0.0

    def cache_key(self) -> str:
        dur_bucket = int(round(self.duration_sec)) if self.duration_sec > 0 else 0
        return f"{self.artist.lower().strip()}|{self.title.lower().strip()}|{dur_bucket}"


@dataclass(frozen=True)
class LRCLibMatch:
    kind: str  # "synced" | "plain"
    synced_lyrics: str
    plain_lyrics: str
    track_name: str
    artist_name: str
    album_name: str = ""
    duration_sec: float = 0.0
    source: str = "lrclib_get"  # "lrclib_get" | "lrclib_search"
    score: float = 1.0


def clean_title_text(text: str, strip_feat: bool = False) -> str:
    """Membersihkan teks judul/artis dari prefiks nomor track dan tag audio umum."""
    value = (text or "").replace("_", " ").strip()
    value = _TRACK_PREFIX_RE.sub("", value)
    value = _BRACKET_NOISE_RE.sub("", value)
    if strip_feat:
        value = _FEAT_RE.sub("", value)
    value = _MULTISPACE_RE.sub(" ", value).strip(" -–—")
    return value


def extract_tags_from_audio(audio_path: str) -> TrackQuery:
    """Membaca metadata dasar dari file audio (mutagen opsional) dengan fallback nama file."""
    artist = ""
    title = ""
    album = ""
    duration_sec = 0.0

    if MutagenFile is not None and os.path.exists(audio_path):
        try:
            audio = MutagenFile(audio_path, easy=True)
            if audio is not None:
                if getattr(audio, "info", None) is not None:
                    duration_sec = float(getattr(audio.info, "length", 0.0) or 0.0)
                tags = getattr(audio, "tags", None) or {}
                if tags:
                    a_val = tags.get("artist") or tags.get("albumartist") or []
                    t_val = tags.get("title") or []
                    al_val = tags.get("album") or []
                    artist = str(a_val[0]).strip() if a_val else ""
                    title = str(t_val[0]).strip() if t_val else ""
                    album = str(al_val[0]).strip() if al_val else ""
        except Exception:
            pass

    stem = Path(audio_path).stem
    if not title:
        cleaned_stem = clean_title_text(stem)
        if " - " in cleaned_stem:
            left, right = cleaned_stem.split(" - ", 1)
            if not artist:
                artist = clean_title_text(left)
            title = clean_title_text(right)
        else:
            title = cleaned_stem

    return TrackQuery(
        artist=clean_title_text(artist),
        title=clean_title_text(title),
        album=clean_title_text(album),
        duration_sec=max(0.0, duration_sec),
    )


def build_query_variants(query: TrackQuery) -> List[TrackQuery]:
    """Menyusun urutan kandidat query dari paling spesifik sampai paling longgar."""
    variants: List[TrackQuery] = []
    seen = set()

    def _add(artist: str, title: str, album: str, dur: float) -> None:
        t = clean_title_text(title)
        a = clean_title_text(artist)
        if not t:
            return
        key = (a.lower(), t.lower(), round(dur))
        if key in seen:
            return
        seen.add(key)
        variants.append(TrackQuery(artist=a, title=t, album=album.strip(), duration_sec=dur))

    _add(query.artist, query.title, query.album, query.duration_sec)
    _add(query.artist, clean_title_text(query.title, strip_feat=True), "", query.duration_sec)
    if query.artist:
        _add("", clean_title_text(query.title, strip_feat=True), "", query.duration_sec)
    return variants


def _similarity(a: str, b: str) -> float:
    a_n = clean_title_text(a, strip_feat=True).lower()
    b_n = clean_title_text(b, strip_feat=True).lower()
    if not a_n or not b_n:
        return 0.0
    return SequenceMatcher(None, a_n, b_n).ratio()


def sanitize_lrc_text(raw_lrc: str) -> str:
    """Membersihkan BOM, zero-width space, CR/LF, dan tag word-ts asing dari hasil LRCLIB."""
    text = (raw_lrc or "").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    out_lines: List[str] = []
    for line in text.splitlines():
        clean = line.replace("\u200b", "").strip()
        if not clean:
            continue
        m = LINE_PATTERN.match(clean)
        if m:
            ts = m.group(1)
            body = WORD_TS_PATTERN.sub("", m.group(2)).strip()
            out_lines.append(f"{ts} {body}" if body else ts)
        elif clean.startswith("[") and clean.endswith("]"):
            out_lines.append(clean)
    return ("\n".join(out_lines) + "\n") if out_lines else ""


class LRCLibClient:
    """
    Klien LRCLIB ringan dengan:
    - Circuit Breaker otomatis saat jaringan putus / 429 / 5xx
    - Cache negatif opsional agar tidak menembak API berulang kali
    - Validasi toleransi durasi (default ±3.0 detik)
    """

    def __init__(
        self,
        base_url: str = LRCLIB_BASE_URL,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout_sec: float = 6.0,
        duration_tolerance_sec: float = 3.0,
        max_consecutive_failures: int = 3,
        cooldown_sec: float = 90.0,
        negative_cache_ttl_sec: float = 7 * 86400.0,
        negative_cache_path: Optional[str] = None,
        http_get_json: Optional[Callable[[str, Dict[str, str], float], Tuple[int, object]]] = None,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.user_agent = user_agent
        self.timeout_sec = timeout_sec
        self.duration_tolerance_sec = duration_tolerance_sec
        self.max_consecutive_failures = max_consecutive_failures
        self.cooldown_sec = cooldown_sec
        self.negative_cache_ttl_sec = negative_cache_ttl_sec
        self.negative_cache_path = negative_cache_path
        self._http_get_json = http_get_json or self._default_get_json
        self._log = log_fn or (lambda _msg: None)

        self._lock = threading.RLock()
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0
        self._neg_cache: Dict[str, float] = {}
        self._load_negative_cache()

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
    def _default_get_json(url: str, headers: Dict[str, str], timeout_sec: float) -> Tuple[int, object]:
        req = Request(url, headers=headers, method="GET")
        try:
            with urlopen(req, timeout=timeout_sec) as resp:
                status = int(getattr(resp, "status", 200))
                raw = resp.read().decode("utf-8", errors="replace")
                return status, json.loads(raw) if raw else None
        except HTTPError as exc:
            return int(exc.code), None
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(str(exc)) from exc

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
                    f"[LRCLIB] Circuit breaker aktif selama {int(self.cooldown_sec)} dtk ({reason})."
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

    def _request_json(self, endpoint: str, params: Dict[str, object]) -> Optional[object]:
        if self.is_circuit_open():
            return None
        query_str = urlencode({k: v for k, v in params.items() if v not in ("", None, 0, 0.0)})
        url = f"{self.base_url}/{endpoint.lstrip('/')}?{query_str}"
        headers = {"User-Agent": self.user_agent, "Accept": "application/json"}
        try:
            status, payload = self._http_get_json(url, headers, self.timeout_sec)
        except Exception as exc:
            self._record_failure(str(exc))
            return None

        if status == 200:
            self._record_success()
            return payload
        if status == 404:
            self._record_success()
            return None
        if status in (429, 500, 502, 503, 504):
            self._record_failure(f"HTTP {status}")
            return None
        return None

    def _entry_to_match(self, entry: object, source: str, score: float) -> Optional[LRCLibMatch]:
        if not isinstance(entry, dict):
            return None
        synced = str(entry.get("syncedLyrics") or "").strip()
        plain = str(entry.get("plainLyrics") or "").strip()
        if entry.get("instrumental"):
            return None
        if synced:
            clean_synced = sanitize_lrc_text(synced)
            if clean_synced:
                return LRCLibMatch(
                    kind="synced",
                    synced_lyrics=clean_synced,
                    plain_lyrics=plain,
                    track_name=str(entry.get("trackName") or ""),
                    artist_name=str(entry.get("artistName") or ""),
                    album_name=str(entry.get("albumName") or ""),
                    duration_sec=float(entry.get("duration") or 0.0),
                    source=source,
                    score=score,
                )
        if plain:
            return LRCLibMatch(
                kind="plain",
                synced_lyrics="",
                plain_lyrics=plain.replace("\u200b", "").strip(),
                track_name=str(entry.get("trackName") or ""),
                artist_name=str(entry.get("artistName") or ""),
                album_name=str(entry.get("albumName") or ""),
                duration_sec=float(entry.get("duration") or 0.0),
                source=source,
                score=score,
            )
        return None

    def _pick_best_search_match(self, query: TrackQuery, results: object) -> Optional[LRCLibMatch]:
        if not isinstance(results, list):
            return None
        best: Optional[LRCLibMatch] = None
        for entry in results:
            if not isinstance(entry, dict) or entry.get("instrumental"):
                continue
            cand_title = str(entry.get("trackName") or "")
            cand_artist = str(entry.get("artistName") or "")
            cand_dur = float(entry.get("duration") or 0.0)

            title_sim = _similarity(query.title, cand_title)
            if title_sim < 0.72:
                continue

            if query.artist:
                artist_sim = _similarity(query.artist, cand_artist)
                if artist_sim < 0.45:
                    continue
                score = title_sim * 0.55 + artist_sim * 0.35
            else:
                score = title_sim * 0.80

            if query.duration_sec > 0 and cand_dur > 0:
                diff = abs(query.duration_sec - cand_dur)
                if diff > max(self.duration_tolerance_sec * 2.0, 6.0):
                    continue
                score += max(0.0, 1.0 - (diff / 6.0)) * 0.15

            match = self._entry_to_match(entry, source="lrclib_search", score=score)
            if match is None:
                continue
            # Prioritaskan syncedLyrics dibanding plainLyrics pada skor seimbang
            effective_score = match.score + (0.05 if match.kind == "synced" else 0.0)
            best_effective = (
                best.score + (0.05 if best.kind == "synced" else 0.0)
                if best is not None
                else -1.0
            )
            if effective_score > best_effective:
                best = match
        return best

    def fetch_for_query(
        self,
        query: TrackQuery,
        use_negative_cache: bool = True,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> Optional[LRCLibMatch]:
        """Mencari lirik di LRCLIB dengan strategi exact /api/get -> fuzzy /api/search."""
        if not query.title or self.is_circuit_open():
            return None
        cache_key = query.cache_key()
        if use_negative_cache and self._is_negatively_cached(cache_key):
            return None

        # 1. Exact /api/get jika artis + judul + durasi tersedia
        if query.artist and query.duration_sec > 0:
            if stop_check and stop_check():
                return None
            payload = self._request_json(
                "get",
                {
                    "artist_name": query.artist,
                    "track_name": query.title,
                    "album_name": query.album,
                    "duration": int(round(query.duration_sec)),
                },
            )
            if isinstance(payload, dict):
                cand_dur = float(payload.get("duration") or 0.0)
                if cand_dur <= 0 or abs(cand_dur - query.duration_sec) <= self.duration_tolerance_sec:
                    match = self._entry_to_match(payload, source="lrclib_get", score=1.0)
                    if match is not None:
                        return match

        # 2. Fallback /api/search dengan beberapa variasi penamaan
        for variant in build_query_variants(query):
            if stop_check and stop_check():
                return None
            if self.is_circuit_open():
                return None
            q_str = f"{variant.artist} {variant.title}".strip()
            results = self._request_json("search", {"q": q_str})
            match = self._pick_best_search_match(query, results)
            if match is not None:
                return match

        if use_negative_cache and not self.is_circuit_open():
            self._mark_not_found(cache_key)
        return None

    def fetch_for_audio(
        self,
        audio_path: str,
        title: str = "",
        artist: str = "",
        album: str = "",
        duration_sec: float = 0.0,
        use_negative_cache: bool = True,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> Optional[LRCLibMatch]:
        """Wrapper praktis yang otomatis membaca tag/nama file audio jika parameter kosong."""
        detected = extract_tags_from_audio(audio_path)
        query = TrackQuery(
            artist=clean_title_text(artist) or detected.artist,
            title=clean_title_text(title) or detected.title,
            album=clean_title_text(album) or detected.album,
            duration_sec=duration_sec if duration_sec > 0 else detected.duration_sec,
        )
        return self.fetch_for_query(
            query,
            use_negative_cache=use_negative_cache,
            stop_check=stop_check,
        )

    @staticmethod
    def save_synced_match(
        audio_path: str,
        match: LRCLibMatch,
        backup_manager: BackupManager,
        base_folder: str,
        create_backup: bool = True,
        output_path: str = "",
    ) -> Optional[str]:
        """Menyimpan hasil syncedLyrics ke file .lrc secara atomik (UTF-8 tanpa BOM) + Auto-Backup."""
        if match.kind != "synced" or not match.synced_lyrics.strip():
            return None
        target_lrc = output_path or (os.path.splitext(audio_path)[0] + ".lrc")
        backup_manager.atomic_write_lines(
            target_lrc,
            [line + "\n" for line in match.synced_lyrics.splitlines()],
            encoding="utf-8",
            base_folder=base_folder,
            create_backup=create_backup,
        )
        return target_lrc
