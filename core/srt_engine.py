"""
Pemroses Subtitle Film (.SRT / .ASS), inspeksi stream internal via ffprobe
(softsub teks + daftar trek audio beserta bahasanya), proteksi tag styling .ASS
saat terjemahan API, aturan keterbacaan subtitle (maks 2 baris, ~42 kar/baris,
durasi 1-6 detik), serta pemindaian rekursif & Smart Matching dua arah.
"""

import difflib
import json
import os
import re
import shutil
import subprocess
import textwrap
import threading
from typing import Callable, Dict, List, Optional, Tuple

from .backup_manager import BackupManager, decode_text_bytes, encoding_for_raw
from .translator import MultiProviderTranslator, norm_banding

VIDEO_EXTENSIONS = (
    ".mkv", ".mp4", ".webm", ".avi", ".mov", ".m4v",
    ".wmv", ".flv", ".mpeg", ".mpg", ".m2ts", ".mts", ".ts", ".ogv",
)
SUBTITLE_EXTENSIONS = (".srt", ".ass")
STATUS_NO_TEXT = "Siap Generate"


def clean_external_process_env() -> Dict[str, str]:
    """Menjalankan FFmpeg/FFprobe dengan pustaka sistem, bukan _internal PyInstaller."""
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("LD_LIBRARY_PATH_64", None)
    original_ld_path = env.pop("LD_LIBRARY_PATH_ORIG", None)
    if original_ld_path:
        env["LD_LIBRARY_PATH"] = original_ld_path
    return env

SRT_BLOCK_PATTERN = re.compile(
    r"(\d+)\s*\r?\n(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,\.]\d{3})([^\r\n]*)\r?\n([\s\S]*?)(?=\r?\n\r?\n|\Z)"
)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
ASS_TAG_PATTERN = re.compile(r"\{[^}]*\}")
RELEASE_BRACKET_PATTERN = re.compile(
    r"\[[^\]]*\]|\([^)]*(?:1080p|720p|2160p|480p|bluray|bdrip|web|x264|x265|hevc|flac|aac)[^)]*\)",
    re.IGNORECASE,
)
RELEASE_TAG_TOKENS = {
    "1080p", "720p", "2160p", "480p", "4k", "uhd", "hdr", "hdr10",
    "bluray", "bdrip", "brrip", "webrip", "webdl", "web", "dl", "hdtv",
    "dvdrip", "remux", "x264", "x265", "h264", "h265", "hevc", "av1",
    "10bit", "8bit", "aac", "ac3", "eac3", "ddp", "dts", "flac", "opus",
    "eng", "en", "ind", "id", "jpn", "ja", "kor", "ko", "chi", "zh",
    "sub", "subs", "forced", "sdh", "cc",
}
SUBTITLE_DIR_HINTS = ("subs", "subtitles", "sub", "subtitle")

IMAGE_SUBTITLE_CODECS = {
    "hdmv_pgs_subtitle",
    "dvd_subtitle",
    "dvb_subtitle",
    "xsub",
}
SOUND_EFFECT_PATTERN = re.compile(
    r"^\([^)]*(?:sigh|laugh|chuckle|cry|sob|gasp|groan|pant|sniff|breath|"
    r"music|applause|cheering|footsteps|door|phone|gun|explosion|sfx)[^)]*\)$",
    re.IGNORECASE,
)


def parse_srt_seconds(tc: str) -> float:
    """Mengonversi timecode SRT 'HH:MM:SS,mmm' menjadi detik."""
    norm = tc.strip().replace(".", ",")
    m = re.match(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})", norm)
    if not m:
        return 0.0
    h, mn, s, ms = map(int, m.groups())
    return h * 3600.0 + mn * 60.0 + s + ms / 1000.0


def format_srt_seconds(seconds: float) -> str:
    """Memformat detik ke timecode SRT 'HH:MM:SS,mmm'."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3600000)
    minutes, rem = divmod(rem, 60000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def clamp_subtitle_duration(
    start_sec: float,
    end_sec: float,
    min_dur: float = 1.0,
    max_dur: float = 6.0,
) -> Tuple[float, float]:
    """Menjaga durasi subtitle tetap nyaman dibaca (rentang 1.0 - 6.0 detik)."""
    s = max(0.0, start_sec)
    dur = max(0.0, end_sec - s)
    if dur < min_dur:
        return s, s + min_dur
    if dur > max_dur:
        return s, s + max_dur
    return s, end_sec


def wrap_subtitle_lines(text: str, max_chars: int = 42, max_lines: int = 2) -> str:
    """
    Membungkus teks dialog subtitle agar setiap baris selalu <= `max_chars`
    dan jumlah baris maksimal `max_lines` baris (default 2 baris).
    """
    clean = " ".join(text.replace("\n", " ").split())
    if not clean:
        return ""
    if len(clean) <= max_chars or max_chars < 15:
        return clean
    wrapped = textwrap.wrap(
        clean,
        width=max_chars,
        break_long_words=True,
        break_on_hyphens=True,
    )
    if len(wrapped) <= max_lines:
        return "\n".join(wrapped)
    head = wrapped[: max_lines - 1]
    last_line = wrapped[max_lines - 1]
    if len(last_line) >= max_chars:
        last_line = last_line[: max_chars - 1].rstrip() + "…"
    else:
        last_line = last_line.rstrip() + "…"
    return "\n".join(head + [last_line])


def protect_ass_tags(raw_text: str) -> Tuple[str, List[str]]:
    """
    Melindungi tag styling .ASS (seperti {\\an8}, {\\pos(...)}, {\\c&H...}) dengan
    placeholder sementara agar tidak rusak oleh API terjemahan.
    """
    tags: List[str] = []

    def _replace(match: re.Match) -> str:
        idx = len(tags)
        tags.append(match.group(0))
        return f"__ASSTAG{idx}__"

    protected = ASS_TAG_PATTERN.sub(_replace, raw_text)
    return protected, tags


def restore_ass_tags(translated_text: str, original_tags: List[str]) -> str:
    """Mengembalikan tag styling .ASS ke teks hasil terjemahan."""
    restored = translated_text
    for idx, tag in enumerate(original_tags):
        pattern = re.compile(rf"__\s*ASSTAG\s*{idx}\s*__", re.IGNORECASE)
        if pattern.search(restored):
            restored = pattern.sub(lambda _m, t=tag: t, restored, count=1)
        else:
            # Jika API menghapus placeholder, tempelkan kembali tag posisi/gaya di awal baris
            if tag.startswith("{\\an") or tag.startswith("{\\pos"):
                restored = f"{tag}{restored}"
    return restored


def is_bilingual_srt(raw: str) -> bool:
    """Membedakan subtitle bilingual dari keterangan efek suara seperti (Sighs)."""
    blocks = SRT_BLOCK_PATTERN.findall(raw)
    if not blocks:
        return False

    parenthesized_count = 0
    for _, _, _, _, body in blocks:
        lines = [line.strip() for line in body.strip().splitlines() if line.strip()]
        for line in lines:
            if re.fullmatch(r"\([^()\n]+\)", line) and not SOUND_EFFECT_PATTERN.match(line):
                parenthesized_count += 1

    return parenthesized_count >= max(2, len(blocks) // 4)


def normalize_media_stem(filename: str) -> str:
    """
    Menormalisasi nama file video/subtitle untuk Smart Matching:
    menghapus ekstensi, tag grup rilis dalam [...], resolusi, codec, dan kode bahasa.
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    stem = RELEASE_BRACKET_PATTERN.sub(" ", stem)
    stem = stem.lower()
    stem = re.sub(r"[^a-z0-9]+", " ", stem)
    tokens = [tok for tok in stem.split() if tok not in RELEASE_TAG_TOKENS]
    return " ".join(tokens) if tokens else " ".join(stem.split())


def _subtitle_priority_key(sub_path: str, video_path: Optional[str] = None) -> Tuple[int, int, str]:
    ext = os.path.splitext(sub_path)[1].lower()
    same_tree = 1
    if video_path:
        v_dir = os.path.abspath(os.path.dirname(video_path))
        s_dir = os.path.abspath(os.path.dirname(sub_path))
        if s_dir == v_dir or s_dir.startswith(v_dir + os.sep):
            same_tree = 0
    format_rank = 0 if ext == ".ass" else 1
    return (same_tree, format_rank, os.path.basename(sub_path).lower())


def find_matching_subtitles_for_video(
    video_path: str,
    subtitle_index: Dict[str, List[str]],
    min_ratio: float = 0.88,
) -> List[str]:
    """Mencocokkan video dengan kandidat subtitle (.ass/.srt) berbasis normalized stem & fuzzy match."""
    video_name = os.path.basename(video_path)
    exact_stem = os.path.splitext(video_name)[0].lower()
    norm_key = normalize_media_stem(video_name)

    matched: List[str] = []
    for key, paths in subtitle_index.items():
        if key == norm_key:
            matched.extend(paths)
        else:
            for p in paths:
                p_stem = os.path.splitext(os.path.basename(p))[0].lower()
                if p_stem == exact_stem or p_stem.startswith(exact_stem + "."):
                    matched.append(p)

    if not matched and norm_key:
        best_paths: List[str] = []
        best_score = 0.0
        for key, paths in subtitle_index.items():
            if not key:
                continue
            score = difflib.SequenceMatcher(None, norm_key, key).ratio()
            if score > best_score and score >= min_ratio:
                best_score = score
                best_paths = paths
        matched.extend(best_paths)

    unique = list(dict.fromkeys(matched))
    unique.sort(key=lambda p: _subtitle_priority_key(p, video_path))
    return unique


def find_matching_video_for_subtitle(
    sub_path: str,
    video_index: Dict[str, List[str]],
    min_ratio: float = 0.88,
) -> Optional[str]:
    """Mencari video pasangan terbaik untuk file subtitle (.srt/.ass) secara rekursif."""
    sub_dir = os.path.abspath(os.path.dirname(sub_path))
    sub_stem_exact = os.path.splitext(os.path.basename(sub_path))[0].lower()
    norm_key = normalize_media_stem(sub_path)

    candidates_direct = video_index.get(norm_key, [])
    if candidates_direct:
        def _rank(v_path: str) -> Tuple[int, int, str]:
            v_dir = os.path.abspath(os.path.dirname(v_path))
            v_stem = os.path.splitext(os.path.basename(v_path))[0].lower()
            is_exact = 0 if (sub_stem_exact == v_stem or sub_stem_exact.startswith(v_stem + ".")) else 1
            if v_dir == sub_dir:
                loc_rank = 0
            elif os.path.basename(sub_dir).lower() in SUBTITLE_DIR_HINTS and os.path.dirname(sub_dir) == v_dir:
                loc_rank = 1
            else:
                loc_rank = 2
            return (loc_rank, is_exact, os.path.basename(v_path).lower())

        return sorted(candidates_direct, key=_rank)[0]

    best_video: Optional[str] = None
    best_score = 0.0
    if norm_key:
        for key, paths in video_index.items():
            if not key:
                continue
            score = difflib.SequenceMatcher(None, norm_key, key).ratio()
            if score > best_score and score >= min_ratio:
                best_score = score
                best_video = paths[0]
    if best_video:
        return best_video

    return cari_video_pendamping(sub_path)


def cari_video_pendamping(sub_path: str) -> Optional[str]:
    """Mencari file video (.mkv/.mp4/dll) dengan nama dasar identik di folder yang sama."""
    sub_dir = os.path.dirname(sub_path)
    sub_name = os.path.basename(sub_path)
    sub_stem, _ = os.path.splitext(sub_name)

    stems = [sub_stem]
    for suffix in (".en", ".id", ".ja", ".ko", ".zh", ".eng", ".ind", ".jpn"):
        if sub_stem.lower().endswith(suffix):
            stems.insert(0, sub_stem[: -len(suffix)])

    for stem in stems:
        base = os.path.join(sub_dir, stem)
        for ext in VIDEO_EXTENSIONS:
            for kandidat in (base + ext, base + ext.upper()):
                if os.path.exists(kandidat):
                    return kandidat
    return None


def probe_media_streams(video_path: str, timeout: float = 8.0) -> Dict[str, object]:
    """
    Memeriksa durasi, stream subtitle internal (softsub teks), dan daftar trek audio
    menggunakan ffprobe dengan timeout singkat dan fallback aman bila ffprobe tidak ada.
    """
    result: Dict[str, object] = {
        "duration": 0.0,
        "subtitles": [],
        "audio_tracks": [],
    }
    ffprobe_path = shutil.which("ffprobe")
    if not ffprobe_path or not video_path or not os.path.isfile(video_path):
        return result

    cmd = [
        ffprobe_path,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        video_path,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=clean_external_process_env(),
        )
        if proc.returncode != 0:
            return result
        data = json.loads(proc.stdout or "{}")
        fmt = data.get("format", {}) or {}
        try:
            result["duration"] = float(fmt.get("duration", 0.0) or 0.0)
        except (TypeError, ValueError):
            result["duration"] = 0.0

        subs: List[Dict[str, str]] = []
        audios: List[Dict[str, str]] = []
        sub_idx = 0
        audio_idx = 0
        for st in data.get("streams", []) or []:
            codec_type = str(st.get("codec_type", "")).lower()
            codec = str(st.get("codec_name", "")).lower()
            tags = st.get("tags", {}) or {}
            lang = str(tags.get("language", "und") or "und")
            title = str(tags.get("title", "") or "")
            if codec_type == "subtitle":
                if codec in IMAGE_SUBTITLE_CODECS:
                    continue
                subs.append(
                    {
                        "sub_index": str(sub_idx),
                        "stream_index": str(st.get("index", sub_idx)),
                        "codec": codec,
                        "lang": lang,
                        "title": title or f"Track {sub_idx + 1}",
                    }
                )
                sub_idx += 1
            elif codec_type == "audio":
                disposition = st.get("disposition", {}) or {}
                is_default = "1" if int(disposition.get("default", 0) or 0) == 1 else "0"
                audios.append(
                    {
                        "audio_index": str(audio_idx),
                        "stream_index": str(st.get("index", audio_idx)),
                        "codec": codec,
                        "lang": lang,
                        "title": title,
                        "default": is_default,
                    }
                )
                audio_idx += 1
        result["subtitles"] = subs
        result["audio_tracks"] = audios
        return result
    except Exception:
        return result


def probe_subtitle_tracks(video_path: str) -> List[Dict[str, str]]:
    """Memeriksa daftar trek subtitle internal (teks) di dalam file video via ffprobe."""
    info = probe_media_streams(video_path)
    return list(info.get("subtitles", []))  # type: ignore[arg-type]


def probe_audio_tracks(video_path: str) -> List[Dict[str, str]]:
    """Memeriksa daftar trek audio di dalam file video via ffprobe."""
    info = probe_media_streams(video_path)
    return list(info.get("audio_tracks", []))  # type: ignore[arg-type]


def select_best_audio_track(
    audio_tracks: List[Dict[str, str]],
    preferred_lang: str = "",
) -> int:
    """
    Memilih indeks trek audio secara deterministik untuk kontainer multi-track:
    1. Cocok bahasa + ditandai default
    2. Cocok bahasa
    3. Ditandai default
    4. Indeks 0 sebagai fallback aman
    """
    if not audio_tracks:
        return 0
    pref = (preferred_lang or "").strip().lower()
    lang_aliases = {pref} if pref else set()
    if pref in ("id", "ind"):
        lang_aliases = {"id", "ind", "indonesian"}
    elif pref in ("en", "eng"):
        lang_aliases = {"en", "eng", "english"}
    elif pref in ("ja", "jpn"):
        lang_aliases = {"ja", "jpn", "japanese"}

    def _rank(item: Tuple[int, Dict[str, str]]) -> Tuple[int, int, int]:
        pos, tr = item
        lang = str(tr.get("lang", "") or "").lower()
        is_def = 1 if str(tr.get("default", "0")) == "1" else 0
        lang_match = 1 if (lang_aliases and lang in lang_aliases) else 0
        idx = int(tr.get("audio_index", pos) or pos)
        return (-lang_match, -is_def, idx)

    best_pos, best_tr = sorted(enumerate(audio_tracks), key=_rank)[0]
    try:
        return int(best_tr.get("audio_index", best_pos))
    except (TypeError, ValueError):
        return best_pos


def build_ffmpeg_audio_extract_cmd(
    ffmpeg_path: str,
    media_path: str,
    output_wav: str,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
    audio_track_index: int = 0,
) -> List[str]:
    """
    Menyusun perintah ffmpeg untuk ekstraksi PCM mono 16 kHz dengan reset start PTS
    (aresample=async=1:first_pts=0) agar video VFR maupun non-zero start PTS tidak drift.
    """
    cmd = [
        ffmpeg_path,
        "-y",
        "-nostats",
        "-loglevel",
        "error",
    ]
    if start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-i", media_path])
    if duration_sec is not None and duration_sec > 0:
        cmd.extend(["-t", f"{duration_sec:.3f}"])
    cmd.extend([
        "-map", f"0:a:{max(0, int(audio_track_index))}",
        "-vn",
        "-af", "aresample=async=1:first_pts=0",
        "-avoid_negative_ts", "make_zero",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        output_wav,
    ])
    return cmd


def format_ass_timestamp(seconds: float) -> str:
    """Memformat detik ke 'H:MM:SS.cc' (pemisah titik) sesuai standar ASS v4+."""
    total_cs = max(0, int(round(seconds * 100)))
    hours, rem = divmod(total_cs, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, centis = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def format_ass_karaoke_line(
    start_sec: float,
    end_sec: float,
    words: List[Tuple[str, float, float]],
    tag: str = "kf",
    style: str = "Default",
    layer: int = 0,
) -> str:
    r"""
    Membentuk baris Dialogue ASS karaoke dengan jumlah sentidetik (\kf / \k)
    yang tepat sama dengan selisih (End - Start) dalam sentidetik.
    """
    s_cs = max(0, int(round(start_sec * 100)))
    e_cs = max(s_cs + 1, int(round(end_sec * 100)))
    total_cs = e_cs - s_cs
    ktag = "k" if tag == "k" else "kf"

    clean_words = [(w.strip(), float(ws), float(we)) for w, ws, we in words if w and w.strip()]
    if not clean_words:
        return ""

    raw_durs = [max(1, int(round(max(0.01, we - ws) * 100))) for _, ws, we in clean_words]
    if len(raw_durs) == 1:
        adj_durs = [total_cs]
    else:
        raw_sum = sum(raw_durs)
        scaled = [max(1, int(round(d * total_cs / raw_sum))) for d in raw_durs[:-1]]
        remainder = total_cs - sum(scaled)
        if remainder < 1:
            # Kurangi dari segmen terpanjang agar tetap >= 1 cs per kata
            deficit = 1 - remainder
            for i in sorted(range(len(scaled)), key=lambda idx: scaled[idx], reverse=True):
                can_take = scaled[i] - 1
                take = min(can_take, deficit)
                scaled[i] -= take
                deficit -= take
                if deficit <= 0:
                    break
            remainder = total_cs - sum(scaled)
        adj_durs = scaled + [max(1, remainder)]

    parts = [f"{{\\{ktag}{dur}}}{word}" for (word, _, _), dur in zip(clean_words, adj_durs)]
    text = " ".join(parts)
    return (
        f"Dialogue: {layer},{format_ass_timestamp(s_cs / 100.0)},"
        f"{format_ass_timestamp(e_cs / 100.0)},{style},,0,0,0,,{text}"
    )


_LANG_ALIAS_GROUPS = (
    {"id", "ind", "indonesian", "in"},
    {"en", "eng", "english"},
    {"ja", "jpn", "japanese"},
    {"ko", "kor", "korean"},
    {"zh", "zho", "chi", "chinese"},
)


def _lang_aliases(code: str) -> set[str]:
    norm = (code or "").strip().lower()
    if not norm or norm in ("auto", "und"):
        return set()
    for group in _LANG_ALIAS_GROUPS:
        if norm in group:
            return set(group)
    return {norm}


def _lang_matches(lang_a: str, lang_b: str) -> bool:
    aliases_a = _lang_aliases(lang_a)
    aliases_b = _lang_aliases(lang_b)
    return bool(aliases_a and aliases_b and (aliases_a & aliases_b))


def select_best_subtitle_track(
    tracks: List[Dict[str, str]],
    source_lang: str = "auto",
    target_lang: str = "id",
) -> int:
    """
    Memilih indeks trek subtitle teks terbaik:
    1. Cocok source_lang (jika bukan auto)
    2. Cocok target_lang (mis. anime sudah punya softsub Indo)
    3. Bahasa umum sumber (eng/en/jpn/ja)
    4. Trek teks pertama (indeks 0)
    """
    if not tracks:
        return 0
    src_aliases = _lang_aliases(source_lang)
    tgt_aliases = _lang_aliases(target_lang)
    if src_aliases:
        for idx, track in enumerate(tracks):
            if str(track.get("lang", "") or "").strip().lower() in src_aliases:
                return idx
    if tgt_aliases:
        for idx, track in enumerate(tracks):
            if str(track.get("lang", "") or "").strip().lower() in tgt_aliases:
                return idx
    for idx, track in enumerate(tracks):
        if str(track.get("lang", "") or "").strip().lower() in ("eng", "en", "jpn", "ja"):
            return idx
    return 0


def extract_subtitle_track(
    video_path: str,
    sub_stream_index: int = 0,
    output_path: Optional[str] = None,
    codec: str = "subrip",
    stream_index: Optional[str] = None,
) -> Optional[str]:
    """
    Mengekstrak trek subtitle internal (softsub .srt/.ass/mov_text) dari video via ffmpeg
    tanpa memerlukan transkripsi GPU.
    """
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path or not os.path.isfile(video_path):
        return None

    ext = ".ass" if codec.lower() in ("ass", "ssa") else ".srt"
    if output_path is None:
        base, _ = os.path.splitext(video_path)
        output_path = f"{base}{ext}"

    tmp_path = f"{output_path}.extract.tmp{ext}"
    map_spec = f"0:{stream_index}" if (stream_index is not None and str(stream_index).isdigit()) else f"0:s:{sub_stream_index}"
    cmd = [
        ffmpeg_path,
        "-y",
        "-v",
        "error",
        "-i",
        video_path,
        "-map",
        map_spec,
        tmp_path,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
            env=clean_external_process_env(),
        )
        if proc.returncode == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            os.replace(tmp_path, output_path)
            return output_path
    except Exception:
        pass
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return None


def extract_softsub_only(
    video_path: str,
    log_callback: Optional[Callable[[str], None]] = None,
    source_lang: str = "auto",
    target_lang: str = "id",
) -> Optional[str]:
    """Ekstraksi trek softsub terbaik untuk dipanggil langsung oleh batch worker."""
    tracks = probe_subtitle_tracks(video_path)
    if not tracks:
        if log_callback:
            log_callback(
                f"[LEWATI - TANPA SOFTSUB] {os.path.basename(video_path)}"
            )
        return None

    chosen_idx = select_best_subtitle_track(tracks, source_lang=source_lang, target_lang=target_lang)
    chosen = tracks[chosen_idx]
    if log_callback:
        log_callback(
            f"[SOFTSUB] Mengekstrak trek #{chosen_idx} "
            f"({chosen['lang']} / {chosen['codec']}) "
            f"dari {os.path.basename(video_path)}..."
        )
    output = extract_subtitle_track(
        video_path,
        sub_stream_index=chosen_idx,
        codec=chosen["codec"],
        stream_index=chosen.get("stream_index"),
    )
    if output and log_callback:
        log_callback(f"[SOFTSUB OK] Tersimpan: {os.path.basename(output)}")
    elif log_callback:
        log_callback(
            f"[GAGAL EKSTRAK SOFTSUB] {os.path.basename(video_path)}"
        )
    return output


def _find_existing_external_sub(video_path: str) -> Optional[str]:
    stem, _ = os.path.splitext(video_path)
    for ext in SUBTITLE_EXTENSIONS:
        cand = f"{stem}{ext}"
        if os.path.isfile(cand) and os.path.getsize(cand) > 0:
            return cand
    return None


def strip_embedded_subtitles(
    video_path: str,
    required_external_sub: Optional[str] = None,
    log_callback: Optional[Callable[[str], None]] = None,
) -> bool:
    """
    Menghapus seluruh trek subtitle internal dari file video (.mp4/.mkv/.webm/dll)
    secara lossless (-c copy -sn) dengan syarat file subtitle eksternal sudah ada.
    """
    nama = os.path.basename(video_path)
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path or not os.path.isfile(video_path):
        if log_callback:
            log_callback(f"[GAGAL HAPUS SOFTSUB] ffmpeg tidak tersedia atau file tidak ada: {nama}")
        return False

    ext_sub = required_external_sub or _find_existing_external_sub(video_path)
    if not ext_sub or not os.path.isfile(ext_sub) or os.path.getsize(ext_sub) <= 0:
        if log_callback:
            log_callback(f"[LEWATI - HAPUS SOFTSUB] Subtitle eksternal belum ada/kosong untuk {nama}")
        return False

    tracks = probe_subtitle_tracks(video_path)
    if not tracks:
        if log_callback:
            log_callback(f"[LEWATI - TANPA SOFTSUB] {nama}")
        return False

    file_size = os.path.getsize(video_path)
    folder = os.path.dirname(os.path.abspath(video_path))
    free_bytes = shutil.disk_usage(folder).free
    if free_bytes < file_size + (10 * 1024 * 1024):
        if log_callback:
            log_callback(f"[GAGAL HAPUS SOFTSUB] Ruang disk tidak cukup untuk remux {nama}")
        return False

    stem, vext = os.path.splitext(video_path)
    tmp_path = f"{stem}.strip.tmp{vext}"
    cmd = [
        ffmpeg_path,
        "-y",
        "-v",
        "error",
        "-i",
        video_path,
        "-map",
        "0",
        "-c",
        "copy",
        "-sn",
        tmp_path,
    ]
    if log_callback:
        log_callback(f"[HAPUS SOFTSUB] Remux tanpa subtitle internal: {nama}...")
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
            env=clean_external_process_env(),
        )
        if proc.returncode == 0 and os.path.isfile(tmp_path) and os.path.getsize(tmp_path) > 0:
            os.replace(tmp_path, video_path)
            if log_callback:
                log_callback(f"[HAPUS SOFTSUB OK] Subtitle internal dihapus dari {nama}")
            return True
        if log_callback:
            err = (proc.stderr or "").strip() or f"exit={proc.returncode}"
            log_callback(f"[GAGAL HAPUS SOFTSUB] {nama}: {err}")
    except Exception as exc:
        if log_callback:
            log_callback(f"[GAGAL HAPUS SOFTSUB] {nama}: {exc}")
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return False


def inspect_movie_item(
    item_path: str,
    backup_mgr: BackupManager,
    base_folder: str,
    matched_video_path: Optional[str] = None,
) -> Dict[str, str]:
    """Mengambil ringkasan status subtitle atau file video untuk tabel antrean mode Film."""
    ext = os.path.splitext(item_path)[1].lower()
    if ext in SUBTITLE_EXTENSIONS:
        video_path = matched_video_path or cari_video_pendamping(item_path)
        if video_path:
            v_ext = os.path.splitext(video_path)[1].lower()
            if os.path.abspath(os.path.dirname(video_path)) != os.path.abspath(os.path.dirname(item_path)):
                media_status = f"{v_ext} cocok (folder terpisah/sub)"
            else:
                media_status = f"{v_ext} ditemukan"
        else:
            media_status = "Subtitle mandiri"

        try:
            with open(item_path, "rb") as f:
                raw = decode_text_bytes(f.read())
            is_bi = is_bilingual_srt(raw) if ext == ".srt" else bool(
                re.search(r"\([^()\n]{3,}\)", raw)
            )
            line_count = len(SRT_BLOCK_PATTERN.findall(raw)) if ext == ".srt" else raw.count("Dialogue:")
        except OSError:
            is_bi = False
            line_count = 0

        backup_path = backup_mgr.get_backup_path(item_path, base_folder)
        status = "Optimal" if is_bi else "Belum Diproses"
        return {
            "path": item_path,
            "filename": os.path.basename(item_path),
            "media_path": video_path or "",
            "media_status": media_status,
            "lang_tempo": f"{ext.upper().lstrip('.')} • {line_count} dialog",
            "tempo_val": "0",
            "status": status,
            "repair_reason": "",
            "has_backup": "1" if os.path.exists(backup_path) else "0",
            "has_softsub": "0",
            "item_type": "subtitle",
        }

    info = probe_media_streams(item_path)
    tracks: List[Dict[str, str]] = list(info.get("subtitles", []))  # type: ignore[arg-type]
    audio_tracks: List[Dict[str, str]] = list(info.get("audio_tracks", []))  # type: ignore[arg-type]
    duration = float(info.get("duration", 0.0) or 0.0)

    if tracks:
        langs = ", ".join(t["lang"] for t in tracks[:3])
        media_status = f"{len(tracks)} softsub ({langs})"
        status = "Siap Ekstrak"
        repair_reason = "Stream subtitle internal ditemukan; gunakan 'Ekstrak Softsub' agar tidak perlu transkripsi GPU."
        has_softsub = "1"
    else:
        audio_info = f" • {len(audio_tracks)} audio" if audio_tracks else ""
        media_status = f"{ext} siap transkripsi{audio_info}"
        status = STATUS_NO_TEXT
        repair_reason = "Tidak ada subtitle eksternal/internal yang cocok. Siap di-generate oleh Whisper."
        has_softsub = "0"

    dur_label = f"{int(duration // 60)}m" if duration >= 60 else "Video"
    return {
        "path": item_path,
        "filename": os.path.basename(item_path),
        "media_path": item_path,
        "media_status": media_status,
        "lang_tempo": f"{ext.upper().lstrip('.')} • {dur_label}",
        "tempo_val": "0",
        "status": status,
        "repair_reason": repair_reason,
        "has_backup": "0",
        "has_softsub": has_softsub,
        "duration_sec": f"{duration:.1f}",
        "item_type": "video",
    }


def scan_movie_directory(
    base_folder: str,
    backup_manager: BackupManager,
    subtitle_folder: str = "",
    filter_text: str = "",
    stop_event: Optional[threading.Event] = None,
) -> List[Dict[str, str]]:
    """
    Memindai koleksi film secara rekursif (termasuk subfolder Subs/, Subtitles/, per-episode)
    serta mendukung folder subtitle terpisah opsional dengan pencocokan cerdas dua arah.
    """
    results: List[Dict[str, str]] = []
    if not os.path.isdir(base_folder):
        return results

    filter_q = filter_text.strip().lower()
    backup_root = os.path.abspath(backup_manager.get_backup_root(base_folder))
    sub_backup_root = (
        os.path.abspath(backup_manager.get_backup_root(subtitle_folder))
        if subtitle_folder and os.path.isdir(subtitle_folder)
        else ""
    )

    scan_roots = [os.path.abspath(base_folder)]
    if subtitle_folder and os.path.isdir(subtitle_folder):
        abs_sub = os.path.abspath(subtitle_folder)
        if abs_sub not in scan_roots:
            scan_roots.append(abs_sub)

    subtitle_index: Dict[str, List[str]] = {}
    video_index: Dict[str, List[str]] = {}
    all_subtitles: List[str] = []
    all_videos: List[str] = []
    seen_sub_abs = set()
    seen_vid_abs = set()

    for scan_root in scan_roots:
        for found_root, _, filenames in os.walk(scan_root):
            if stop_event and stop_event.is_set():
                return results
            abs_found = os.path.abspath(found_root)
            if abs_found.startswith(backup_root) or (
                sub_backup_root and abs_found.startswith(sub_backup_root)
            ):
                continue

            for fname in sorted(filenames):
                if stop_event and stop_event.is_set():
                    return results
                full = os.path.join(found_root, fname)
                abs_full = os.path.abspath(full)
                ext = os.path.splitext(fname)[1].lower()
                if ext in SUBTITLE_EXTENSIONS:
                    if abs_full in seen_sub_abs:
                        continue
                    seen_sub_abs.add(abs_full)
                    all_subtitles.append(full)
                    key = normalize_media_stem(fname)
                    subtitle_index.setdefault(key, []).append(full)
                elif ext in VIDEO_EXTENSIONS:
                    if abs_full in seen_vid_abs:
                        continue
                    seen_vid_abs.add(abs_full)
                    all_videos.append(full)
                    key = normalize_media_stem(fname)
                    video_index.setdefault(key, []).append(full)

    for sub_path in all_subtitles:
        if stop_event and stop_event.is_set():
            break
        if filter_q and filter_q not in sub_path.lower():
            continue
        matched_video = find_matching_video_for_subtitle(sub_path, video_index)
        results.append(
            inspect_movie_item(
                sub_path,
                backup_manager,
                base_folder,
                matched_video_path=matched_video,
            )
        )

    for video_path in sorted(all_videos):
        if stop_event and stop_event.is_set():
            break
        if filter_q and filter_q not in video_path.lower():
            continue
        matched_subs = find_matching_subtitles_for_video(video_path, subtitle_index)
        if not matched_subs:
            results.append(inspect_movie_item(video_path, backup_manager, base_folder))

    return results


class SRTEngine:
    """Mesin ekstraksi softsub dan penerjemahan bilingual subtitle film (.SRT dan .ASS)."""

    def __init__(
        self,
        translator: MultiProviderTranslator,
        backup_manager: BackupManager,
        log_callback: Optional[Callable[[str], None]] = None,
    ):
        self.translator = translator
        self.backup_manager = backup_manager
        self.log_callback = log_callback

    def _log(self, msg: str) -> None:
        if self.log_callback:
            self.log_callback(msg)

    def extract_softsub_only(
        self,
        video_path: str,
        source_lang: str = "auto",
        target_lang: str = "id",
    ) -> Optional[str]:
        """Mengekstrak trek subtitle internal (softsub) terbaik ke file eksternal tanpa menerjemahkan."""
        self.last_extracted_sub_lang = "und"
        tracks = probe_subtitle_tracks(video_path)
        if not tracks:
            self._log(f"[LEWATI - TANPA SOFTSUB] {os.path.basename(video_path)}")
            return None
        chosen_idx = select_best_subtitle_track(tracks, source_lang=source_lang, target_lang=target_lang)
        chosen = tracks[chosen_idx]
        self.last_extracted_sub_lang = str(chosen.get("lang", "und") or "und")
        self._log(
            f"[SOFTSUB] Mengekstrak trek #{chosen_idx} ({chosen['lang']} / {chosen['codec']}) dari {os.path.basename(video_path)}..."
        )
        out = extract_subtitle_track(
            video_path,
            sub_stream_index=chosen_idx,
            codec=chosen["codec"],
            stream_index=chosen.get("stream_index"),
        )
        if out:
            self._log(f"[SOFTSUB OK] Tersimpan: {os.path.basename(out)}")
        else:
            self._log(f"[GAGAL EKSTRAK SOFTSUB] {os.path.basename(video_path)}")
        return out

    def strip_embedded_subtitles(
        self,
        video_path: str,
        required_external_sub: Optional[str] = None,
    ) -> bool:
        """Menghapus trek subtitle internal dari file video via ffmpeg (-c copy -sn)."""
        return strip_embedded_subtitles(
            video_path=video_path,
            required_external_sub=required_external_sub,
            log_callback=self._log,
        )

    def process_item(
        self,
        item_path: str,
        base_folder: str,
        enable_bilingual: bool = True,
        target_only: bool = False,
        extract_embedded: bool = True,
        max_chars_per_line: int = 42,
        source_lang: str = "auto",
        target_lang: str = "id",
        create_backup: bool = True,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> bool:
        """Memproses file .srt/.ass atau mengekstrak subtitle dari .mkv/.mp4 lalu menerjemahkannya."""
        self.last_fallback_count = 0
        ext = os.path.splitext(item_path)[1].lower()
        target_sub_path = item_path

        if ext in VIDEO_EXTENSIONS:
            if not extract_embedded:
                self._log(f"[LEWATI - EKSTRAKSI NONAKTIF] {os.path.basename(item_path)}")
                return False
            if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
                self._log("[PERINGATAN] Paket sistem 'ffmpeg/ffprobe' belum terpasang untuk ekstraksi.")
                return False
            extracted = self.extract_softsub_only(
                item_path,
                source_lang=source_lang,
                target_lang=target_lang,
            )
            if not extracted:
                return False
            target_sub_path = extracted
            ext = os.path.splitext(extracted)[1].lower()
            if _lang_matches(getattr(self, "last_extracted_sub_lang", ""), target_lang):
                self._log(
                    f"[LEWATI - BAHASA SAMA] {os.path.basename(target_sub_path)} "
                    f"sudah berbahasa '{target_lang}', terjemahan dilewati."
                )
                return True

        if target_only and ext in (".srt", ".ass"):
            stats = translate_subtitle_target_only(
                target_sub_path,
                translator=self.translator,
                target_lang=target_lang,
                source_lang=source_lang,
                backup_manager=self.backup_manager,
                create_backup=create_backup,
            )
            self.last_fallback_count = int(stats.get("fallback_count", 0))
            self._log(
                f"[SELESAI TARGET ONLY] {os.path.basename(target_sub_path)} "
                f"({stats.get('total_lines', 0)} baris, fallback={stats.get('fallback_count', 0)})"
            )
            return True

        if ext == ".srt":
            return self._process_srt_file(
                target_sub_path,
                base_folder,
                enable_bilingual=enable_bilingual,
                max_chars_per_line=max_chars_per_line,
                source_lang=source_lang,
                target_lang=target_lang,
                create_backup=create_backup,
                stop_check=stop_check,
            )
        if ext == ".ass":
            return self._process_ass_file(
                target_sub_path,
                base_folder,
                enable_bilingual=enable_bilingual,
                max_chars_per_line=max_chars_per_line,
                source_lang=source_lang,
                target_lang=target_lang,
                create_backup=create_backup,
                stop_check=stop_check,
            )
        return False

    def _process_srt_file(
        self,
        srt_path: str,
        base_folder: str,
        enable_bilingual: bool = True,
        max_chars_per_line: int = 42,
        source_lang: str = "auto",
        target_lang: str = "id",
        create_backup: bool = True,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> bool:
        nama = os.path.basename(srt_path)
        with open(srt_path, "rb") as f:
            mentah = f.read()
        enc = encoding_for_raw(mentah)
        konten = decode_text_bytes(mentah)

        blocks = SRT_BLOCK_PATTERN.findall(konten)
        if not blocks:
            self._log(f"[LEWATI - FORMAT SRT KOSONG] {nama}")
            return False

        teks_bersih_list: List[str] = []
        valid_indices: List[int] = []
        dialog_asli_list: List[str] = []

        for idx, (_, _, _, _, body) in enumerate(blocks):
            baris_bersih = [b.strip() for b in body.strip().splitlines() if b.strip()]
            gabung = " ".join(baris_bersih).strip()
            polos = HTML_TAG_PATTERN.sub("", gabung).strip()
            dialog_asli_list.append(gabung)
            if (
                polos
                and re.search(r"\w", polos)
                and not SOUND_EFFECT_PATTERN.match(polos)
            ):
                valid_indices.append(idx)
                teks_bersih_list.append(polos)

        if not teks_bersih_list:
            self._log(f"[LEWATI - TANPA DIALOG] {nama}")
            return False

        peta_terj: Dict[int, str] = {}
        if enable_bilingual:
            self._log(f"[TERJEMAH SRT] {nama} ({len(teks_bersih_list)} dialog)...")
            hasil = self.translator.translate_many(
                teks_bersih_list,
                sumber=source_lang,
                target_lang=target_lang,
                stop_check=stop_check,
            )
            if len(hasil) != len(valid_indices):
                self._log(f"[HENTI AMAN] {nama} dibatalkan sebelum penulisan.")
                return False
            peta_terj = dict(zip(valid_indices, hasil))

        output_blocks: List[str] = []
        prev_end_sec = 0.0
        for seq_num, (idx, (_nomor_urut, tc_start, tc_end, tc_extra, _)) in enumerate(enumerate(blocks), 1):
            raw_s = parse_srt_seconds(tc_start)
            raw_e = parse_srt_seconds(tc_end)
            if raw_s < prev_end_sec:
                raw_s = prev_end_sec
            if raw_e <= raw_s:
                raw_e = raw_s + 1.0
            s_sec, e_sec = clamp_subtitle_duration(raw_s, raw_e, 1.0, 6.0)
            if e_sec <= s_sec:
                e_sec = s_sec + 0.001
            prev_end_sec = e_sec
            timecode = f"{format_srt_seconds(s_sec)} --> {format_srt_seconds(e_sec)}{tc_extra}"
            asli_wrapped = wrap_subtitle_lines(
                dialog_asli_list[idx], max_chars=max_chars_per_line, max_lines=2
            )
            if enable_bilingual and idx in peta_terj:
                terj = peta_terj[idx].strip()
                if terj and norm_banding(terj) != norm_banding(
                    HTML_TAG_PATTERN.sub("", dialog_asli_list[idx])
                ):
                    terj_wrapped = wrap_subtitle_lines(
                        f"({terj})", max_chars=max_chars_per_line, max_lines=2
                    )
                    blok_teks = f"{asli_wrapped}\n{terj_wrapped}"
                else:
                    blok_teks = asli_wrapped
            else:
                blok_teks = asli_wrapped

            output_blocks.append(f"{seq_num}\n{timecode.strip()}\n{blok_teks}\n")

        hasil_akhir = "\n".join(output_blocks) + "\n"
        self.backup_manager.atomic_write_text(
            srt_path,
            hasil_akhir,
            encoding="utf-8",
            base_folder=base_folder,
            create_backup=create_backup,
        )
        self._log(f"[SELESAI SRT] {nama}")
        return True

    def _process_ass_file(
        self,
        ass_path: str,
        base_folder: str,
        enable_bilingual: bool = True,
        max_chars_per_line: int = 42,
        source_lang: str = "auto",
        target_lang: str = "id",
        create_backup: bool = True,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> bool:
        nama = os.path.basename(ass_path)
        with open(ass_path, "rb") as f:
            mentah = f.read()
        enc = encoding_for_raw(mentah)
        lines = decode_text_bytes(mentah).splitlines()

        dialogue_indices: List[int] = []
        dialogue_parts: Dict[int, Tuple[str, str, List[str]]] = {}
        teks_untuk_terj: List[str] = []

        for idx, line in enumerate(lines):
            if line.startswith("Dialogue:"):
                parts = line.split(",", 9)
                if len(parts) == 10:
                    prefix = ",".join(parts[:9])
                    raw_text = parts[9].strip()
                    asli_only = re.split(r"\\N\s*\(", raw_text)[0].strip()
                    protected_text, ass_tags = protect_ass_tags(
                        asli_only.replace("\\N", " ").strip()
                    )
                    polos = ASS_TAG_PATTERN.sub("", asli_only).replace("\\N", " ").strip()
                    if polos and re.search(r"\w", polos):
                        dialogue_indices.append(idx)
                        dialogue_parts[idx] = (prefix, asli_only, ass_tags)
                        teks_untuk_terj.append(protected_text)

        if not teks_untuk_terj:
            self._log(f"[LEWATI - TANPA DIALOGUE ASS] {nama}")
            return False

        peta_terj: Dict[int, str] = {}
        if enable_bilingual:
            self._log(f"[TERJEMAH ASS] {nama} ({len(teks_untuk_terj)} baris, tag styling dilindungi)...")
            hasil = self.translator.translate_many(
                teks_untuk_terj,
                sumber=source_lang,
                target_lang=target_lang,
                stop_check=stop_check,
            )
            if len(hasil) != len(dialogue_indices):
                self._log(f"[HENTI AMAN] {nama} dibatalkan sebelum penulisan.")
                return False
            peta_terj = dict(zip(dialogue_indices, hasil))

        baru: List[str] = []
        for idx, line in enumerate(lines):
            if idx not in dialogue_parts:
                baru.append(line + "\n")
                continue

            prefix, asli_only, ass_tags = dialogue_parts[idx]
            polos = ASS_TAG_PATTERN.sub("", asli_only).replace("\\N", " ").strip()
            if enable_bilingual and idx in peta_terj:
                terj_raw = peta_terj[idx].strip()
                terj_clean = ASS_TAG_PATTERN.sub("", restore_ass_tags(terj_raw, [])).strip()
                # Hilangkan sisa placeholder dari terjemahan bawah agar rapi
                terj_clean = re.sub(r"__\s*ASSTAG\s*\d+\s*__", "", terj_clean, flags=re.IGNORECASE).strip()
                if terj_clean and norm_banding(terj_clean) != norm_banding(polos):
                    wrapped_terj = wrap_subtitle_lines(
                        f"({terj_clean})", max_chars=max_chars_per_line, max_lines=2
                    ).replace("\n", "\\N")
                    # Pastikan tag styling asli ({\an8}, {\pos(...)}, dll.) tetap utuh di baris atas
                    baru.append(f"{prefix},{asli_only}\\N{wrapped_terj}\n")
                    continue
            baru.append(f"{prefix},{asli_only}\n")

        self.backup_manager.atomic_write_lines(
            ass_path,
            baru,
            encoding="utf-8",
            base_folder=base_folder,
            create_backup=create_backup,
        )
        self._log(f"[SELESAI ASS] {nama}")
        return True


# ============================================================================
# Mode "Hapus Bahasa Asli (Target Saja)" — Semua Bahasa Sumber (In-Place)
# ============================================================================

ENCODING_FALLBACK_ORDER = ("utf-8-sig", "utf-8", "utf-16", "cp1252", "shift_jis")
_ASS_VECTOR_RE = re.compile(r"\{[^}]*\\p[1-9]\d*[^}]*\}", re.IGNORECASE)
_ASS_KARAOKE_RE = re.compile(r"\\k[fo]?\d+", re.IGNORECASE)
_ASS_BLOCK_RE = re.compile(r"\{[^}]*\}")
_SRT_HTML_RE = re.compile(r"</?(?:i|b|u|s|font\b[^>]*)>", re.IGNORECASE)
_BOTH_TAG_RE = re.compile(r"(\{[^}]*\}|</?(?:i|b|u|s|font\b[^>]*)>)", re.IGNORECASE)
_KEEP_STYLE_TAG_RE = re.compile(
    r"\\(?:an\d+|pos\([^)]*\)|move\([^)]*\)|org\([^)]*\)|clip\([^)]*\)|iclip\([^)]*\)|frz-?[\d.]+|fad\([^)]*\)|fade\([^)]*\)|[1-4]?c&H[0-9A-Fa-f]+&|fn[^\\}]+|fs[\d.]+|b[01]|i[01])"
)
_CJK_OR_HANGUL_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def read_text_with_fallback_encoding(file_path: str) -> str:
    """Membaca file subtitle dengan urutan fallback encoding dan mengembalikan str."""
    with open(file_path, "rb") as f:
        raw = f.read()
    for enc in ENCODING_FALLBACK_ORDER:
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace")


def protect_subtitle_tags(text: str) -> Tuple[str, List[str]]:
    """Melindungi tag override .ass ({...}) dan HTML .srt (<i>, <b>, <font>) dengan [[TAG_n]]."""
    tags: List[str] = []

    def _sub(match: re.Match) -> str:
        idx = len(tags)
        tags.append(match.group(0))
        return f"[[TAG_{idx}]]"

    return _BOTH_TAG_RE.sub(_sub, text), tags


def restore_subtitle_tags(text: str, tags: List[str]) -> str:
    """Mengembalikan seluruh placeholder [[TAG_n]] ke tag asli secara utuh."""
    out = text
    for idx, tag in enumerate(tags):
        out = out.replace(f"[[TAG_{idx}]]", tag)
    return out


def is_ass_vector_drawing(raw_text: str) -> bool:
    r"""Mendeteksi event gambar vektor .ass (mengandung tag {\p1} dst)."""
    return bool(_ASS_VECTOR_RE.search(raw_text or ""))


def extract_ass_karaoke_info(raw_text: str) -> Tuple[bool, str, str]:
    r"""
    Mendeteksi baris karaoke .ass ({\k...}, {\kf...}, {\ko...}).
    Mengembalikan (is_karaoke, prefix_style_tags, merged_plain_text).
    """
    if not _ASS_KARAOKE_RE.search(raw_text or ""):
        return False, "", raw_text
    kept_tags: List[str] = []
    for block in _ASS_BLOCK_RE.findall(raw_text):
        for m in _KEEP_STYLE_TAG_RE.findall(block):
            if m not in kept_tags:
                kept_tags.append(m)
    prefix = "{" + "".join(kept_tags) + "}" if kept_tags else ""
    plain = _ASS_BLOCK_RE.sub("", raw_text)
    plain = " ".join(plain.replace(chr(92) + "N", " ").split())
    return True, prefix, plain


def _looks_like_target_indonesian(text: str) -> bool:
    if _CJK_OR_HANGUL_RE.search(text):
        return False
    low = f" {text.lower()} "
    id_markers = (" yang ", " dan ", " tidak ", " ini ", " itu ", " di ", " ke ", " aku ", " kamu ", " kita ", " ada ", " bisa ", " sudah ", " untuk ")
    return sum(1 for m in id_markers if m in low) >= 1


def strip_existing_bilingual_source(text: str, target_lang: str = "id", is_ass: bool = False) -> str:
    """
    Jika baris input sudah terlanjur bilingual (tepat 2 bagian dipisah \\N atau newline,
    bukan dialog dua pembicara '- ...'), buang bagian sumber pertama secara aman.
    """
    sep = (chr(92) + "N") if is_ass else "\n"
    parts = text.split(sep)
    if len(parts) < 2:
        return text

    # Baris terjemahan hasil wrap dapat menghasilkan lebih dari dua bagian:
    # sumber\\Nterjemahan-baris-1\\Nterjemahan-baris-2.
    # Cari suffix target yang dibungkus tanda (...) atau dikenali sebagai bahasa target,
    # lalu buang seluruh bagian sumber beserta baris sumber tambahan yang ikut terbungkus.
    if len(parts) > 2:
        for target_start in range(1, len(parts)):
            suffix = sep.join(parts[target_start:])
            suffix_plain = _BOTH_TAG_RE.sub("", suffix).strip()
            prefix_plain = sep.join(_BOTH_TAG_RE.sub("", p).strip() for p in parts[:target_start])

            parenthesized = (
                len(suffix_plain) >= 2
                and suffix_plain.startswith("(")
                and suffix_plain.endswith(")")
            )
            indonesian_suffix = (
                target_lang.lower().startswith("id")
                and _looks_like_target_indonesian(suffix_plain)
            )
            source_is_cjk = bool(_CJK_OR_HANGUL_RE.search(prefix_plain))
            suffix_is_cjk = bool(_CJK_OR_HANGUL_RE.search(suffix_plain))

            if (parenthesized and (source_is_cjk or indonesian_suffix or not suffix_is_cjk)) or (
                indonesian_suffix and not _looks_like_target_indonesian(prefix_plain)
            ):
                cleaned = suffix.strip()
                if cleaned.startswith("(") and cleaned.endswith(")"):
                    cleaned = cleaned[1:-1].strip()
                return cleaned

    p1, p2 = parts[0].strip(), parts[1].strip()
    if not p1 or not p2:
        return text
    # Jangan potong dialog dua pembicara
    if p1.startswith("-") and p2.startswith("-"):
        return text
    p1_plain = _BOTH_TAG_RE.sub("", p1).strip()
    p2_plain = _BOTH_TAG_RE.sub("", p2).strip()
    if p1_plain.startswith("-") and p2_plain.startswith("-"):
        return text

    p1_cjk = bool(_CJK_OR_HANGUL_RE.search(p1_plain))
    p2_cjk = bool(_CJK_OR_HANGUL_RE.search(p2_plain))
    is_indonesian_target_pair = (
        target_lang.lower().startswith("id")
        and _looks_like_target_indonesian(p2_plain)
        and not _looks_like_target_indonesian(p1_plain)
    )

    # Pola bilingual lama: baris sumber, lalu terjemahan dibungkus (...) seluruhnya.
    # Jangan menghapus kurung SDH pada teks satu bahasa seperti "(sighs)".
    if len(p2_plain) >= 2 and p2_plain.startswith("(") and p2_plain.endswith(")"):
        if (p1_cjk and not p2_cjk) or is_indonesian_target_pair:
            inner = p2_plain[1:-1].strip()
            if inner:
                p2_plain = inner
                p2 = p2.strip()
                if p2.startswith("(") and p2.endswith(")"):
                    p2 = p2[1:-1].strip()
            return p2

    if p1_cjk and not p2_cjk:
        return p2
    if target_lang.lower().startswith("id") and _looks_like_target_indonesian(p2_plain) and not _looks_like_target_indonesian(p1_plain):
        return p2
    return text


def _translate_batch_safe(
    translator,
    texts: List[str],
    source_lang: str,
    target_lang: str,
) -> Tuple[List[str], int]:
    """
    Menerjemahkan satu kelompok baris (15-25 baris). Jika API gagal / rate limit,
    mempertahankan teks asli (tidak pernah string kosong) dan mengembalikan jumlah fallback.
    """
    if not texts:
        return [], 0
    if translator is None:
        return list(texts), len(texts)
    try:
        if hasattr(translator, "translate_batch"):
            res = translator.translate_batch(texts, source_lang=source_lang, target_lang=target_lang)
        elif hasattr(translator, "terjemahkan_batch"):
            res = translator.terjemahkan_batch(texts, source_lang, target_lang)
        elif hasattr(translator, "translate"):
            res = [translator.translate(t, source_lang=source_lang, target_lang=target_lang) for t in texts]
        else:
            return list(texts), len(texts)
    except Exception:
        return list(texts), len(texts)

    if not isinstance(res, list) or len(res) != len(texts):
        return list(texts), len(texts)

    out: List[str] = []
    fallbacks = 0
    for orig, tr_txt in zip(texts, res):
        clean = str(tr_txt or "").strip()
        if not clean:
            out.append(orig)
            fallbacks += 1
        else:
            out.append(clean)
    return out, fallbacks


def translate_subtitle_target_only(
    file_path: str,
    translator,
    target_lang: str = "id",
    source_lang: str = "auto",
    batch_size: int = 20,
    backup_manager=None,
    create_backup: bool = True,
) -> Dict[str, object]:
    r"""
    Mode 'Hapus Bahasa Asli (Target Saja)' untuk file .srt maupun .ass semua bahasa.
    Mengganti teks in-place dengan terjemahan target sambil menjaga:
    - Nomor urut, timestamp, Layer/Style/Name/Margin, dan urutan asli event .ass
    - Event gambar vektor {\p1} dibiarkan utuh
    - Baris karaoke {\k...} digabung & diterjemahkan sebagai kalimat utuh
    - Tag .ass ({...}) dan HTML .srt (<i>, <b>, <font>) dilindungi via [[TAG_n]]
    - Fallback API aman mempertahankan teks asli (tidak pernah string kosong)
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in (".srt", ".ass"):
        raise ValueError(f"Format subtitle tidak didukung: {ext}")

    raw_content = read_text_with_fallback_encoding(file_path)
    is_ass = ext == ".ass"
    bsize = max(1, min(25, int(batch_size)))

    if create_backup and backup_manager is not None:
        try:
            backup_manager.buat_backup(file_path)
        except Exception:
            pass

    total_translated = 0
    fallback_count = 0
    skipped_vector = 0

    if is_ass:
        lines = raw_content.splitlines(keepends=False)
        targets: List[Tuple[int, str, str, List[str]]] = []  # (line_idx, prefix_cols, style_prefix, tags)
        work_texts: List[str] = []

        for idx, line in enumerate(lines):
            if not line.startswith("Dialogue:"):
                continue
            parts = line.split(",", 9)
            if len(parts) < 10:
                continue
            prefix_cols = ",".join(parts[:9]) + ","
            body = parts[9]
            if is_ass_vector_drawing(body):
                skipped_vector += 1
                continue
            is_k, style_prefix, k_plain = extract_ass_karaoke_info(body)
            if is_k:
                if not k_plain.strip():
                    continue
                targets.append((idx, prefix_cols, style_prefix, []))
                work_texts.append(k_plain)
            else:
                cleaned_body = strip_existing_bilingual_source(body, target_lang=target_lang, is_ass=True)
                if cleaned_body != body:
                    lines[idx] = prefix_cols + cleaned_body
                    total_translated += 1
                    continue
                prot, tags = protect_subtitle_tags(cleaned_body)
                if not prot.strip():
                    continue
                targets.append((idx, prefix_cols, "", tags))
                work_texts.append(prot)

        for start in range(0, len(work_texts), bsize):
            chunk_in = work_texts[start : start + bsize]
            chunk_out, fb = _translate_batch_safe(translator, chunk_in, source_lang, target_lang)
            fallback_count += fb
            for offset, translated in enumerate(chunk_out):
                line_idx, prefix_cols, style_prefix, tags = targets[start + offset]
                restored = restore_subtitle_tags(translated, tags)
                if not restored.strip():
                    restored = restore_subtitle_tags(chunk_in[offset], tags)
                if style_prefix:
                    lines[line_idx] = prefix_cols + style_prefix + restored
                else:
                    lines[line_idx] = prefix_cols + restored
                total_translated += 1

        final_text = "\n".join(lines) + ("\n" if raw_content.endswith(("\n", "\r")) else "")
    else:
        # Format .srt: pertahankan nomor urut, timestamp, dan struktur blok
        blocks = re.split(r"\r?\n\r?\n", raw_content.strip())
        parsed_blocks: List[Tuple[List[str], Optional[int], Optional[str]]] = []
        work_texts = []
        tag_list: List[List[str]] = []

        for block in blocks:
            blines = block.splitlines()
            if len(blines) >= 3 and "-->" in blines[1]:
                body = "\n".join(blines[2:])
                cleaned_body = strip_existing_bilingual_source(body, target_lang=target_lang, is_ass=False)
                if cleaned_body != body:
                    parsed_blocks.append((blines[:2], None, cleaned_body))
                    total_translated += 1
                    continue
                prot, tags = protect_subtitle_tags(cleaned_body)
                if prot.strip():
                    work_idx = len(work_texts)
                    work_texts.append(prot)
                    tag_list.append(tags)
                    parsed_blocks.append((blines[:2], work_idx, None))
                else:
                    parsed_blocks.append((blines, None, None))
            else:
                parsed_blocks.append((blines, None, None))

        translated_all: List[str] = []
        for start in range(0, len(work_texts), bsize):
            chunk_in = work_texts[start : start + bsize]
            chunk_out, fb = _translate_batch_safe(translator, chunk_in, source_lang, target_lang)
            fallback_count += fb
            translated_all.extend(chunk_out)

        rebuilt_blocks: List[str] = []
        for head_lines, w_idx, local_text in parsed_blocks:
            if local_text is not None:
                rebuilt_blocks.append("\n".join(head_lines) + "\n" + local_text)
            elif w_idx is None:
                rebuilt_blocks.append("\n".join(head_lines))
            else:
                restored = restore_subtitle_tags(translated_all[w_idx], tag_list[w_idx])
                if not restored.strip():
                    restored = restore_subtitle_tags(work_texts[w_idx], tag_list[w_idx])
                rebuilt_blocks.append("\n".join(head_lines) + "\n" + restored)
                total_translated += 1

        final_text = "\n\n".join(rebuilt_blocks) + "\n"

    tmp_path = file_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        f.write(final_text)
    os.replace(tmp_path, file_path)

    return {
        "file_path": file_path,
        "format": ext.lstrip("."),
        "total_lines": total_translated,
        "fallback_count": fallback_count,
        "skipped_vector": skipped_vector,
    }
