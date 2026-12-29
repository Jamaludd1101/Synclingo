from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence

try:
    from mutagen import File as MutagenFile  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    MutagenFile = None  # type: ignore[assignment]


MODEL_SMALL = "small"
MODEL_TURBO = "large-v3-turbo"
DEFAULT_COMPUTE_TYPE = "int8_float16"

VIDEO_EXTENSIONS = {".mkv", ".mp4", ".avi", ".webm", ".mov", ".m4v"}

HARD_GENRE_KEYWORDS = (
    "rap",
    "hip hop",
    "hip-hop",
    "trap",
    "drill",
    "grime",
    "metal",
    "hardcore",
    "screamo",
    "breakcore",
    "speedcore",
)

MINIMAL_VOCAL_KEYWORDS = (
    "instrumental",
    "phonk",
    "montagem",
    "brazilian phonk",
    "funk automotivo",
    "karaoke",
    "off vocal",
)

MODIFIED_AUDIO_PATTERN = re.compile(
    r"\b(slowed|reverb|sped\s*up|speed\s*up|nightcore|daycore|remix|mashup|megamashup|bootleg|flip|edit)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ModelDecision:
    model: str
    compute_type: str
    strict_vad: bool
    reason: str
    has_embedded_lyrics: bool = False
    musicbrainz_track_id: str = ""
    genre: str = ""


def _read_audio_tags(media_path: Path) -> dict[str, list[str]]:
    """Baca tag Vorbis (FLAC/OGG), ID3 (MP3), dan MP4 secara seragam tanpa internet."""
    if MutagenFile is None or not media_path.is_file():
        return {}

    try:
        audio = MutagenFile(media_path, easy=False)
    except Exception:
        return {}

    if audio is None or not getattr(audio, "tags", None):
        return {}

    normalized: dict[str, list[str]] = defaultdict(list)
    tags = audio.tags

    def add_values(key: str, raw: object) -> None:
        clean_key = key.strip().upper()
        if raw is None:
            return
        if isinstance(raw, (list, tuple)):
            for item in raw:
                add_values(clean_key, item)
            return
        text = getattr(raw, "text", None)
        if isinstance(text, (list, tuple)):
            for item in text:
                val = str(item).strip()
                if val:
                    normalized[clean_key].append(val)
            return
        val = str(text if text is not None else raw).strip()
        if val:
            normalized[clean_key].append(val)

    for raw_key, raw_val in tags.items():
        key_str = str(raw_key)
        upper_key = key_str.upper()

        # Frame ID3 kustom dari MusicBrainz Picard (mis. "TXXX:MusicBrainz Track Id")
        if upper_key.startswith("TXXX:"):
            sub_key = upper_key.split(":", 1)[1].replace(" ", "_")
            add_values(sub_key, raw_val)
        elif upper_key == "TCON":
            add_values("GENRE", raw_val)
        elif upper_key == "TIT2":
            add_values("TITLE", raw_val)
        elif upper_key.startswith("USLT") or upper_key.startswith("SYLT"):
            add_values("EMBEDDED_LYRICS", raw_val)
        elif upper_key in {"LYRICS", "UNSYNCEDLYRICS", "\xa9LYR"}:
            add_values("EMBEDDED_LYRICS", raw_val)
        elif upper_key == "\xa9GEN":
            add_values("GENRE", raw_val)
        elif upper_key == "\xa9NAM":
            add_values("TITLE", raw_val)
        elif "MUSICBRAINZ TRACK ID" in upper_key:
            add_values("MUSICBRAINZ_TRACKID", raw_val)
        elif "MUSICBRAINZ RELEASE GROUP ID" in upper_key:
            add_values("MUSICBRAINZ_RELEASEGROUPID", raw_val)
        else:
            add_values(upper_key.replace(" ", "_"), raw_val)

    return dict(normalized)



TRACK_PREFIX_PATTERN = re.compile(
    r"^(?:\[[0-9]{1,3}\]|\(?[0-9]{1,3}\)?)[\s._-]+(?=[A-Za-z0-9])"
)
NOISE_TAG_PATTERN = re.compile(
    r"\s*[\(\[]"
    r"(?:official\s*(?:audio|video|music\s*video|lyric\s*video|mv|visualizer)|"
    r"lyrics?|audio|visualizer|hd|hq|4k|1080p|flac|mp3|320\s*kbps|explicit|clean)"
    r"[\)\]]",
    re.IGNORECASE,
)
GENERIC_PARENT_FOLDERS = {
    "musik", "music", "audio", "songs", "lagu",
    "video", "videos", "film", "movies", "downloads",
    "desktop", "home", "tmp", "temp", "media", "output",
}


def _clean_filename_stem(stem: str) -> str:
    """Menghapus awalan nomor trek dan tag noise umum dari nama file."""
    cleaned = TRACK_PREFIX_PATTERN.sub("", stem.strip())
    cleaned = NOISE_TAG_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" -_.")
    return cleaned or stem.strip()


def extract_media_metadata_fallback(media_path: str | Path) -> dict[str, object]:
    """
    Mengekstrak metadata (title, artist, language, duration_sec, has_musicbrainz).
    Jika tag MusicBrainz / ARTIST / TITLE kosong, otomatis fallback ke nama file
    (hapus nomor trek & tag noise) dan nama folder induk bila relevan.
    """
    path = Path(media_path)
    tags = _read_audio_tags(path) if path.suffix.lower() not in VIDEO_EXTENSIONS else {}

    mb_track_id = (tags.get("MUSICBRAINZ_TRACKID") or [""])[0].strip()
    title = (tags.get("TITLE") or [""])[0].strip()
    artist = (
        (tags.get("ARTIST") or [""])[0].strip()
        or (tags.get("TPE1") or [""])[0].strip()
        or (tags.get("\xa9ART") or [""])[0].strip()
        or (tags.get("ALBUMARTIST") or [""])[0].strip()
    )
    language = (
        (tags.get("LANGUAGE") or [""])[0].strip()
        or (tags.get("TLAN") or [""])[0].strip()
    ).lower()

    duration_sec = 0.0
    if MutagenFile is not None and path.is_file() and path.suffix.lower() not in VIDEO_EXTENSIONS:
        try:
            audio_obj = MutagenFile(path, easy=False)
            info = getattr(audio_obj, "info", None)
            if info is not None and getattr(info, "length", None):
                duration_sec = float(info.length)
        except Exception:
            duration_sec = 0.0

    # Fallback dari nama file jika title/artist kosong
    cleaned_stem = _clean_filename_stem(path.stem)
    if (not title or not artist) and " - " in cleaned_stem:
        left, right = cleaned_stem.split(" - ", 1)
        if not artist and left.strip():
            artist = left.strip()
        if not title and right.strip():
            title = right.strip()

    if not title:
        title = cleaned_stem

    if not artist and path.parent and path.parent.name:
        parent_name = path.parent.name.strip()
        if parent_name.lower() not in GENERIC_PARENT_FOLDERS and not parent_name.startswith("."):
            artist = parent_name

    return {
        "title": title,
        "artist": artist,
        "language": language,
        "duration_sec": duration_sec,
        "has_musicbrainz": bool(mb_track_id),
        "musicbrainz_track_id": mb_track_id,
    }


def read_embedded_lyrics(media_path: str | Path) -> str:
    """
    Mengekstrak teks lirik tertanam (LYRICS / UNSYNCEDLYRICS / USLT / SYLT / ©lyr)
    dari file audio agar bisa langsung dipakai forced alignment tanpa transkripsi penuh.
    """
    path = Path(media_path)
    if not path.is_file() or path.suffix.lower() in VIDEO_EXTENSIONS:
        return ""
    tags = _read_audio_tags(path)
    values = tags.get("EMBEDDED_LYRICS", [])
    if not values:
        return ""
    return "\n".join(v.strip() for v in values if v and v.strip()).strip()


def strip_embedded_lyrics(media_path: str | Path) -> bool:
    """
    Menghapus seluruh tag lirik tertanam (LYRICS / UNSYNCEDLYRICS / USLT / SYLT / ©lyr)
    dari file audio agar tidak bertabrakan dengan file .lrc eksternal di pemutar musik.
    """
    path = Path(media_path)
    if MutagenFile is None or not path.is_file() or path.suffix.lower() in VIDEO_EXTENSIONS:
        return False
    try:
        audio = MutagenFile(path, easy=False)
    except Exception:
        return False
    if audio is None or not getattr(audio, "tags", None):
        return False

    tags = audio.tags
    keys_to_remove = [
        k for k in list(tags.keys())
        if str(k).upper().startswith("USLT")
        or str(k).upper().startswith("SYLT")
        or str(k).upper() in {"LYRICS", "UNSYNCEDLYRICS", "©LYR"}
    ]
    if not keys_to_remove:
        return False
    try:
        for k in keys_to_remove:
            del tags[k]
        audio.save()
        return True
    except Exception:
        return False


def select_whisper_model(
    media_path: str | Path,
    *,
    chars_per_sec: float | None = None,
    mode: str = "auto",
    available_vram_mb: int | None = None,
) -> ModelDecision:
    """
    Pilih model Whisper optimal untuk RTX 3050 (4 GB VRAM) memakai kuantisasi int8_float16.

    Prioritas sinyal:
    1. Mode film/video -> langsung large-v3-turbo untuk akurasi dialog & multibahasa.
    2. Tag MusicBrainz + GENRE (instrumental/phonk -> small + VAD ketat; rap/metal -> turbo).
    3. Kata kunci judul / nama file (slowed, reverb, remix, mashup, sped up -> turbo).
    4. Kepadatan teks (chars_per_sec >= 19.0 -> turbo).
    5. Default vokal normal -> small.
    """
    path = Path(media_path)
    is_video = mode == "film" or path.suffix.lower() in VIDEO_EXTENSIONS

    if is_video:
        return ModelDecision(
            model=MODEL_TURBO,
            compute_type=DEFAULT_COMPUTE_TYPE,
            strict_vad=True,
            reason="Mode film/video: prioritas akurasi dialog multibahasa",
        )

    tags = _read_audio_tags(path)
    mb_track_id = (tags.get("MUSICBRAINZ_TRACKID") or [""])[0]
    release_types = " ".join(
        tags.get("RELEASETYPE", []) + tags.get("MUSICBRAINZ_ALBUMTYPE", [])
    ).lower()
    genres_list = tags.get("GENRE", [])
    genre_text = ", ".join(genres_list)
    genre_lower = genre_text.lower()
    title_text = " ".join(tags.get("TITLE", []))
    combined_title = f"{path.stem} {title_text}".strip()
    has_embedded_lyrics = bool(tags.get("EMBEDDED_LYRICS"))

    # 1. Instrumental / phonk minim vokal: cegah halusinasi berulang & hemat waktu
    if any(kw in genre_lower for kw in MINIMAL_VOCAL_KEYWORDS) or any(
        kw in combined_title.lower() for kw in MINIMAL_VOCAL_KEYWORDS
    ):
        return ModelDecision(
            model=MODEL_SMALL,
            compute_type=DEFAULT_COMPUTE_TYPE,
            strict_vad=True,
            reason="Genre/judul minim vokal (phonk/instrumental): small + VAD ketat",
            has_embedded_lyrics=has_embedded_lyrics,
            musicbrainz_track_id=mb_track_id,
            genre=genre_text,
        )

    # 2. Genre vokal cepat / artikulasi berat dari tag MusicBrainz / GENRE
    matched_genre = next((kw for kw in HARD_GENRE_KEYWORDS if kw in genre_lower), None)
    if matched_genre:
        return ModelDecision(
            model=MODEL_TURBO,
            compute_type=DEFAULT_COMPUTE_TYPE,
            strict_vad=False,
            reason=f"Tag genre '{matched_genre}' terdeteksi",
            has_embedded_lyrics=has_embedded_lyrics,
            musicbrainz_track_id=mb_track_id,
            genre=genre_text,
        )

    # 3. Audio modifikasi (slowed, reverb, remix, mashup) dari judul, nama file, atau RELEASETYPE Picard
    title_match = MODIFIED_AUDIO_PATTERN.search(combined_title)
    if title_match or "remix" in release_types:
        trigger = title_match.group(0) if title_match else "release-type:remix"
        return ModelDecision(
            model=MODEL_TURBO,
            compute_type=DEFAULT_COMPUTE_TYPE,
            strict_vad=True,
            reason=f"Audio modifikasi terdeteksi ({trigger})",
            has_embedded_lyrics=has_embedded_lyrics,
            musicbrainz_track_id=mb_track_id,
            genre=genre_text,
        )

    # 4. Kepadatan lirik tinggi (mis. rap cepat yang tidak tertulis di tag genre)
    if chars_per_sec is not None and chars_per_sec >= 19.0:
        return ModelDecision(
            model=MODEL_TURBO,
            compute_type=DEFAULT_COMPUTE_TYPE,
            strict_vad=False,
            reason=f"Tempo lirik padat ({chars_per_sec:.1f} kar/dtk >= 19.0)",
            has_embedded_lyrics=has_embedded_lyrics,
            musicbrainz_track_id=mb_track_id,
            genre=genre_text,
        )

    # 5. Prioritas akurasi untuk vokal bernyanyi (nada panjang, vibrato, falsetto)
    #    bila kapasitas VRAM/memori diketahui mencukupi (>= 3500 MiB)
    if available_vram_mb is not None and available_vram_mb >= 3500:
        return ModelDecision(
            model=MODEL_TURBO,
            compute_type=DEFAULT_COMPUTE_TYPE,
            strict_vad=False,
            reason=f"Konten musik bernyanyi dengan VRAM cukup ({available_vram_mb} MiB >= 3500 MiB)",
            has_embedded_lyrics=has_embedded_lyrics,
            musicbrainz_track_id=mb_track_id,
            genre=genre_text,
        )

    # 6. Default ringan untuk vokal normal
    mb_note = " (tag MusicBrainz terbaca)" if mb_track_id else " (tanpa tag MusicBrainz)"
    return ModelDecision(
        model=MODEL_SMALL,
        compute_type=DEFAULT_COMPUTE_TYPE,
        strict_vad=False,
        reason=f"Vokal tempo normal{mb_note}",
        has_embedded_lyrics=has_embedded_lyrics,
        musicbrainz_track_id=mb_track_id,
        genre=genre_text,
    )


def group_items_by_model(
    items: Sequence[tuple[str | Path, float | None]],
    *,
    mode: str = "auto",
    overrides: Mapping[str, str] | None = None,
) -> list[tuple[str, list[tuple[Path, ModelDecision]]]]:
    """
    Kelompokkan antrean batch berdasarkan nama model (small dulu, lalu large-v3-turbo)
    agar workers/batch_worker.py cukup memuat & membongkar tiap model GPU sekali saja.
    Mendukung override manual per path melalui parameter `overrides`.
    """
    buckets: dict[str, list[tuple[Path, ModelDecision]]] = defaultdict(list)
    override_map = overrides or {}

    for media_path, cps in items:
        path = Path(media_path)
        decision = select_whisper_model(path, chars_per_sec=cps, mode=mode)
        manual_model = override_map.get(str(path)) or override_map.get(str(path.resolve()))
        if manual_model and manual_model.lower() in (MODEL_SMALL, MODEL_TURBO):
            manual = manual_model.lower()
            decision = ModelDecision(
                model=manual,
                compute_type=decision.compute_type,
                strict_vad=decision.strict_vad,
                reason=f"Override manual pengguna: {manual}",
                has_embedded_lyrics=decision.has_embedded_lyrics,
                musicbrainz_track_id=decision.musicbrainz_track_id,
                genre=decision.genre,
            )
        buckets[decision.model].append((path, decision))

    preferred_order = (MODEL_SMALL, MODEL_TURBO)
    ordered_keys = [m for m in preferred_order if m in buckets] + [
        m for m in buckets if m not in preferred_order
    ]
    return [(model_name, buckets[model_name]) for model_name in ordered_keys]


def summarize_decisions(decisions: Iterable[ModelDecision]) -> dict[str, int]:
    """Ringkas jumlah file per model untuk ditampilkan sebelum/sesudah batch."""
    counts: dict[str, int] = defaultdict(int)
    for d in decisions:
        counts[d.model] += 1
    return dict(counts)
