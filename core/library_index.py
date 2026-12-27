"""
In-memory library index untuk SyncLingo:
- Menyimpan seluruh hasil pemindaian folder (185+ file) di RAM agar pencarian &
  perpindahan chip filter berjalan instan tanpa membaca ulang file dari disk.
- Mengintegrasikan core/model_selector.py (tag MusicBrainz, genre, kata kunci modifikasi,
  kepadatan kar/dtk, dan keberadaan lirik tertanam).
- Mendeteksi skor kualitas & potensi halusinasi (pengulangan kata/suku kata > 4x beruntun).
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

from .backup_manager import decode_text_bytes
from .model_selector import MODEL_SMALL, MODEL_TURBO, extract_media_metadata_fallback, select_whisper_model

import json

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".config", "synclingo")
LIBRARY_CACHE_PATH = os.path.join(CACHE_DIR, "library_cache.json")


def load_library_cache() -> Dict[str, Dict[str, object]]:
    """Memuat cache metadata & keputusan model agar pemindaian ulang jauh lebih cepat."""
    try:
        with open(LIBRARY_CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data
    except (OSError, ValueError, TypeError):
        pass
    return {}


def save_library_cache(cache: Dict[str, Dict[str, object]]) -> None:
    """Menyimpan cache metadata secara atomik ke ~/.config/synclingo/library_cache.json."""
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        tmp = LIBRARY_CACHE_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
        os.replace(tmp, LIBRARY_CACHE_PATH)
    except OSError:
        pass


def get_file_signature(file_path: str) -> Tuple[int, int]:
    """Mengembalikan (mtime_ns, size) untuk invalidasi cache instan."""
    try:
        st = os.stat(file_path)
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)

WORD_TS_STRIP = re.compile(r"<\d{2}:\d{2}\.\d{2,3}>\s*")
LINE_TS_STRIP = re.compile(r"^(?:\[\d{2}:\d{2}\.\d{2,3}\])+\s*")
TOKEN_PATTERN = re.compile(r"[a-zA-ZÀ-ÿ0-9']+")

STATUS_READY_SHORT = "Siap Generate"


_WORD_TS_PARSE = re.compile(r"<(\d{1,2}):(\d{2}(?:\.\d{1,3})?)>")


def _parse_word_tokens_with_ts(text: str) -> List[Tuple[str, Optional[float]]]:
    """Mengekstrak token kata beserta timestamp (detik) dari tag <mm:ss.xx> jika tersedia."""
    raw = LINE_TS_STRIP.sub("", text).replace("\u200b", " ").strip()
    if not raw:
        return []
    parts = _WORD_TS_PARSE.split(raw)
    # parts: [prefix_text, mm, ss, seg_text, mm, ss, seg_text, ...]
    items: List[Tuple[str, Optional[float]]] = []
    current_ts: Optional[float] = None
    first_chunk = parts[0]
    for tok in TOKEN_PATTERN.findall(first_chunk.replace("-", " ")):
        items.append((tok.lower(), None))
    i = 1
    while i + 2 < len(parts):
        try:
            current_ts = int(parts[i]) * 60.0 + float(parts[i + 1])
        except ValueError:
            current_ts = None
        seg_text = parts[i + 2]
        for tok in TOKEN_PATTERN.findall(seg_text.replace("-", " ")):
            items.append((tok.lower(), current_ts))
        i += 3
    return items


def is_hallucinated_line(
    text: str,
    max_consecutive_repeats: int = 4,
    max_repeat_gap_sec: float = 1.5,
) -> Tuple[bool, str]:
    """
    Mendeteksi baris hasil halusinasi Whisper berupa pengulangan kata atau suku kata
    identik lebih dari `max_consecutive_repeats` kali berturut-turut.
    Jika timestamp per-kata (<mm:ss.xx>) tersedia, pengulangan berjarak wajar
    (chorus, rata-rata jeda > `max_repeat_gap_sec`) TIDAK dianggap halusinasi.
    """
    tok_ts = _parse_word_tokens_with_ts(text)
    if len(tok_ts) <= max_consecutive_repeats:
        return False, ""

    run_word = tok_ts[0][0]
    run_ts: List[Optional[float]] = [tok_ts[0][1]]
    for tok, ts in tok_ts[1:]:
        if tok == run_word:
            run_ts.append(ts)
            if len(run_ts) > max_consecutive_repeats:
                valid_ts = [t for t in run_ts if t is not None]
                if len(valid_ts) >= 2:
                    span = valid_ts[-1] - valid_ts[0]
                    avg_gap = span / max(1, len(valid_ts) - 1)
                    if avg_gap > max_repeat_gap_sec:
                        # Chorus / chant berjarak wajar, bukan loop halusinasi
                        continue
                return True, f"Pengulangan kata '{run_word}' {len(run_ts)}x beruntun"
        else:
            run_word = tok
            run_ts = [ts]
    return False, ""


def detect_file_hallucination(
    file_path: str,
    max_scan_lines: int = 120,
    reference_text: str = "",
) -> Tuple[bool, str]:
    """Memeriksa apakah file .lrc/.srt/.ass mengandung indikasi halusinasi berulang."""
    if not file_path or not os.path.isfile(file_path):
        return False, ""
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in (".lrc", ".srt", ".ass"):
        return False, ""

    try:
        with open(file_path, "rb") as f:
            raw = f.read(64 * 1024)
        lines = decode_text_bytes(raw).splitlines()
    except OSError:
        return False, ""

    ref_norm_tokens: Dict[str, int] = {}
    if reference_text:
        for _rline in reference_text.splitlines():
            _rbody = WORD_TS_STRIP.sub("", LINE_TS_STRIP.sub("", _rline)).strip()
            _rtoks = TOKEN_PATTERN.findall(_rbody.lower())
            _rword, _rcnt = "", 0
            for _rt in _rtoks:
                if _rt == _rword:
                    _rcnt += 1
                else:
                    _rword, _rcnt = _rt, 1
                if _rcnt > ref_norm_tokens.get(_rword, 0):
                    ref_norm_tokens[_rword] = _rcnt

    prev_norm = ""
    same_line_run = 0
    flagged_count = 0
    first_reason = ""

    for line in lines[:max_scan_lines]:
        stripped = line.strip()
        if not stripped:
            continue
        if ext == ".ass":
            if not stripped.startswith("Dialogue:"):
                continue
            parts = stripped.split(",", 9)
            if len(parts) < 10:
                continue
            text = re.sub(r"\{[^}]*\}", "", parts[9]).replace("\\N", " ").strip()
        elif ext == ".lrc":
            if not LINE_TS_STRIP.match(stripped):
                continue
            raw_lrc_body = LINE_TS_STRIP.sub("", stripped).replace("\u200b", "").strip()
            text = WORD_TS_STRIP.sub("", raw_lrc_body).strip()
        else:
            if "-->" in stripped or stripped.isdigit():
                continue
            text = re.sub(r"<[^>]+>", "", stripped).strip()

        if not text:
            continue

        # 1. Pengulangan kata dalam satu baris > 4x
        bad, reason = is_hallucinated_line(raw_lrc_body if ext == ".lrc" else text, max_consecutive_repeats=4)
        if bad:
            _m_ref = re.search(r"Pengulangan kata '([^']+)' (\d+)x", reason)
            if _m_ref and ref_norm_tokens.get(_m_ref.group(1), 0) >= int(_m_ref.group(2)):
                bad = False
        if bad:
            flagged_count += 1
            if not first_reason:
                first_reason = reason
            if flagged_count >= 1:
                return True, first_reason

        # 2. Pengulangan baris identik >= 4 baris beruntun
        norm_line = " ".join(TOKEN_PATTERN.findall(text.lower()))
        if norm_line and norm_line == prev_norm:
            same_line_run += 1
            if same_line_run >= 4:
                return True, f"Baris identik berulang {same_line_run + 1}x"
        else:
            prev_norm = norm_line
            same_line_run = 0

    return False, ""


def compute_file_hash(file_path: str, chunk_bytes: int = 64 * 1024) -> str:
    """
    Menghitung partial hash (SHA-256 16 hex) dari potongan awal, tengah, dan akhir file
    beserta ukuran file untuk mendeteksi perubahan di bagian mana pun dari file besar.
    """
    import hashlib
    if not file_path or not os.path.isfile(file_path):
        return ""
    try:
        size = os.path.getsize(file_path)
        h = hashlib.sha256()
        h.update(str(size).encode("ascii"))
        with open(file_path, "rb") as f:
            if size <= chunk_bytes * 3:
                h.update(f.read())
            else:
                # Awal
                h.update(f.read(chunk_bytes))
                # Tengah
                f.seek(max(0, (size // 2) - (chunk_bytes // 2)))
                h.update(f.read(chunk_bytes))
                # Akhir
                f.seek(max(0, size - chunk_bytes))
                h.update(f.read(chunk_bytes))
        return h.hexdigest()[:16]
    except OSError:
        return ""


def build_media_cache_key(file_path: str, duration_sec: float = 0.0) -> str:
    """
    Membentuk kunci cache deterministik dari kombinasi ukuran file, durasi presisi,
    dan partial hash (awal, tengah, akhir file).
    """
    if not file_path or not os.path.isfile(file_path):
        return ""
    try:
        size = os.path.getsize(file_path)
    except OSError:
        return ""
    phash = compute_file_hash(file_path)
    dur_ms = int(round(max(0.0, float(duration_sec or 0.0)) * 1000))
    return f"{size}:{dur_ms}:{phash}"


def has_valid_lrc_timestamps(file_path: str) -> bool:
    """Memastikan file .lrc tidak kosong dan timestamp barisnya tidak mundur secara ekstrem."""
    if not file_path or not os.path.isfile(file_path):
        return False
    ext = os.path.splitext(file_path)[1].lower()
    if ext != ".lrc":
        return True
    try:
        with open(file_path, "rb") as f:
            raw = f.read(128 * 1024)
        lines = decode_text_bytes(raw).splitlines()
    except OSError:
        return False
    ts_re = re.compile(r"^\[(\d{1,2}):(\d{2}(?:\.\d{1,3})?)\]")
    prev_ts = -1.0
    found = 0
    for line in lines:
        m = ts_re.match(line.strip())
        if not m:
            continue
        cur = int(m.group(1)) * 60.0 + float(m.group(2))
        if cur < prev_ts - 0.5:
            return False
        prev_ts = cur
        found += 1
    return found > 0


def classify_quality_bucket(item: Dict[str, str]) -> str:
    """
    Mengelompokkan baris ke chip filter cepat:
    - 'ready': belum ada teks (siap generate)
    - 'check': perlu repair, gagal, atau terdeteksi potensi halusinasi
    - 'clean': sudah Optimal / GPU Aligned / Generated tanpa masalah
    """
    status = item.get("status", "")
    if status in ("Belum Ada Teks (Siap Generate)", "Siap Generate", "Ready to Generate"):
        return "ready"
    if item.get("aligned_verified") == "1" and status in ("GPU Aligned", "Optimal", "Generated", "Di-generate Ulang", "Regenerated"):
        return "clean"
    if (
        status in ("Perlu Repair", "Needs Repair", "Perlu Cek", "Needs Check", "Gagal", "Failed")
        or item.get("hallucination") == "1"
    ):
        return "check"
    if status in (
        "Optimal",
        "GPU Aligned",
        "Generated",
        "Generated oleh Whisper",
        "Di-generate Ulang",
        "Regenerated",
        "Instrumental",
    ):
        return "clean"
    return "other"


def enrich_item_metadata(item: Dict[str, str], mode: str = "lyrics", overrides_path: Optional[str] = None) -> Dict[str, str]:
    """
    Melengkapi entri hasil pemindaian dengan:
    - status ringkas ('Siap Generate' / 'Perlu Cek' dll.)
    - keputusan model otomatis dari core/model_selector.py
    - indikator halusinasi & kategori filter
    """
    enriched = dict(item)
    raw_status = enriched.get("status", "")
    if raw_status == "Belum Ada Teks (Siap Generate)":
        enriched["status"] = STATUS_READY_SHORT

    file_path = enriched.get("path", "")
    media_path = enriched.get("media_path", "") or file_path
    try:
        tempo_val = float(enriched.get("tempo_val", "0") or 0.0)
    except ValueError:
        tempo_val = 0.0
    cps = tempo_val if tempo_val > 0 else None

    # Hormati status aligned_verified selama file belum berubah dari luar & timestamp valid
    is_locked_verified = False
    if enriched.get("aligned_verified") == "1" and file_path and os.path.isfile(file_path):
        cur_mtime, _cur_size = get_file_signature(file_path)
        cur_hash = compute_file_hash(file_path)
        saved_mtime = str(enriched.get("verified_mtime_ns", ""))
        saved_hash = str(enriched.get("verified_hash", ""))
        if (
            str(cur_mtime) == saved_mtime
            and saved_hash
            and cur_hash == saved_hash
            and has_valid_lrc_timestamps(file_path)
        ):
            is_locked_verified = True
            enriched["hallucination"] = "0"
            enriched["hallucination_reason"] = ""
            if enriched["status"] in ("Perlu Cek", "Needs Check", "Perlu Repair", "Needs Repair", "Belum Diproses"):
                enriched["status"] = "GPU Aligned"

    try:
        dur_val = float(enriched.get("duration_sec", "0") or 0.0)
    except ValueError:
        dur_val = 0.0
    ov_path = OVERRIDES_PATH if overrides_path is None else overrides_path
    is_ignored_hal = (
        enriched.get("ignore_hallucination") == "1"
        or has_ignore_hallucination_override(file_path, dur_val, path=ov_path)
    )
    if is_ignored_hal and file_path and os.path.isfile(file_path) and has_valid_lrc_timestamps(file_path):
        enriched["ignore_hallucination"] = "1"
        enriched["hallucination"] = "0"
        enriched["hallucination_reason"] = ""
        existing_reason = enriched.get("repair_reason", "").strip()
        if existing_reason.lower().startswith("halusinasi:"):
            enriched["repair_reason"] = ""
        if enriched["status"] in ("Perlu Cek", "Needs Check", "Perlu Repair", "Needs Repair", "Belum Diproses"):
            enriched["status"] = "Optimal"
        is_locked_verified = True
    elif is_ignored_hal:
        enriched["ignore_hallucination"] = "1"
    else:
        enriched.setdefault("ignore_hallucination", "0")

    # Deteksi halusinasi pada file teks eksisting (kecuali sudah terkunci terverifikasi / ditandai OK)
    has_hallucination, hal_reason = (False, "") if is_locked_verified else detect_file_hallucination(file_path)
    if has_hallucination:
        enriched["hallucination"] = "1"
        enriched["hallucination_reason"] = hal_reason
        if enriched["status"] in ("GPU Aligned", "Optimal", "Belum Diproses", "Generated"):
            enriched["status"] = "Perlu Cek"
        existing_reason = enriched.get("repair_reason", "").strip()
        enriched["repair_reason"] = (
            f"{existing_reason} | Halusinasi: {hal_reason}" if existing_reason else f"Halusinasi: {hal_reason}"
        )
    else:
        enriched["hallucination"] = "0"
        enriched["hallucination_reason"] = ""

    # Keputusan model Whisper otomatis via core/model_selector.py
    selector_mode = "film" if mode == "movie" else "auto"
    decision = select_whisper_model(media_path, chars_per_sec=cps, mode=selector_mode)
    enriched["recommended_model"] = decision.model
    enriched["compute_type"] = decision.compute_type
    enriched["strict_vad"] = "1" if decision.strict_vad else "0"
    enriched["model_reason"] = decision.reason
    enriched["has_embedded_lyrics"] = "1" if decision.has_embedded_lyrics else "0"
    enriched["musicbrainz_track_id"] = decision.musicbrainz_track_id
    enriched["genre"] = decision.genre
    enriched.setdefault("model_override", "")

    fallback_meta = extract_media_metadata_fallback(media_path)
    enriched["meta_title"] = str(fallback_meta.get("title", ""))
    enriched["meta_artist"] = str(fallback_meta.get("artist", ""))
    enriched["meta_language"] = str(fallback_meta.get("language", ""))
    enriched["has_musicbrainz"] = "1" if fallback_meta.get("has_musicbrainz") else "0"

    if decision.has_embedded_lyrics and enriched["status"] == STATUS_READY_SHORT:
        base_ms = enriched.get("media_status", "")
        if "lirik tertanam" not in base_ms.lower():
            enriched["media_status"] = f"{base_ms} • lirik tertanam"

    enriched["quality_bucket"] = classify_quality_bucket(enriched)
    return enriched


OVERRIDES_PATH = os.path.join(CACHE_DIR, "file_overrides.json")


def load_file_overrides(path: str = OVERRIDES_PATH) -> Dict[str, Dict[str, str]]:
    """Memuat override manual per file (forced_language, manual_lyric_candidate, output_profile)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {
                str(k): {str(sk): str(sv) for sk, sv in v.items()}
                for k, v in data.items()
                if isinstance(v, dict)
            }
    except (OSError, ValueError, TypeError):
        pass
    return {}


def has_ignore_hallucination_override(
    file_path: str,
    duration_sec: float = 0.0,
    path: str = OVERRIDES_PATH,
) -> bool:
    """Mengecek apakah file ditandai OK secara persisten (abaikan cek halusinasi)."""
    if not file_path or not os.path.isfile(file_path):
        return False
    overrides = load_file_overrides(path)
    if not overrides:
        return False
    key = build_media_cache_key(file_path, duration_sec)
    if not key:
        return False
    if overrides.get(key, {}).get("ignore_hallucination") == "1":
        return True
    parts = key.split(":", 2)
    if len(parts) == 3 and parts[2]:
        size_part, _dur_part, phash_part = parts
        for k, val in overrides.items():
            if val.get("ignore_hallucination") != "1":
                continue
            k_parts = k.split(":", 2)
            if len(k_parts) == 3 and k_parts[0] == size_part and k_parts[2] == phash_part:
                return True
    return False


def save_file_override(
    identity_key: str,
    *,
    forced_language: Optional[str] = None,
    manual_lyric_candidate: Optional[str] = None,
    output_profile: Optional[str] = None,
    ignore_hallucination: Optional[str] = None,
    path: str = OVERRIDES_PATH,
) -> Dict[str, str]:
    """Menyimpan override manual per file secara atomik berdasarkan kunci identitas file."""
    if not identity_key:
        return {}
    data = load_file_overrides(path)
    entry = dict(data.get(identity_key, {}))
    if forced_language is not None:
        entry["forced_language"] = forced_language.strip().lower()
    if manual_lyric_candidate is not None:
        entry["manual_lyric_candidate"] = manual_lyric_candidate.strip()
    if output_profile is not None:
        entry["output_profile"] = output_profile.strip().lower()
    if ignore_hallucination is not None:
        flag = str(ignore_hallucination).strip().lower()
        if flag in ("1", "true", "yes"):
            entry["ignore_hallucination"] = "1"
        else:
            entry.pop("ignore_hallucination", None)
    if entry:
        data[identity_key] = entry
    else:
        data.pop(identity_key, None)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except OSError:
        pass
    return entry


def validate_output_file_on_disk(
    file_path: str,
    media_duration_sec: float = 0.0,
    overrides_path: Optional[str] = None,
    reference_text: str = "",
) -> Dict[str, str]:
    """
    Validator tunggal yang dijalankan baik saat pemindaian awal maupun segera setelah
    penulisan atomik selesai — menjamin status UI sebelum dan sesudah relog selalu identik.
    """
    if not file_path or not os.path.isfile(file_path):
        return {
            "status": "Siap Generate",
            "hallucination": "0",
            "hallucination_reason": "",
            "repair_reason": "File output tidak ditemukan di disk",
            "valid": "0",
        }

    ov_path = OVERRIDES_PATH if overrides_path is None else overrides_path
    ignored_hal = has_ignore_hallucination_override(file_path, media_duration_sec, path=ov_path)
    bad_hal, hal_reason = (False, "") if ignored_hal else detect_file_hallucination(file_path, reference_text=reference_text)
    if bad_hal:
        return {
            "status": "Perlu Cek",
            "hallucination": "1",
            "hallucination_reason": hal_reason,
            "repair_reason": f"Halusinasi: {hal_reason}",
            "valid": "0",
        }

    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".lrc":
        if not has_valid_lrc_timestamps(file_path):
            return {
                "status": "Perlu Cek",
                "hallucination": "0",
                "hallucination_reason": "",
                "repair_reason": "Timestamp LRC kosong atau mundur",
                "valid": "0",
            }
        if media_duration_sec > 0.0:
            try:
                with open(file_path, "rb") as f:
                    lines = decode_text_bytes(f.read(256 * 1024)).splitlines()
                ts_re = re.compile(r"^\[(\d{1,2}):(\d{2}(?:\.\d{1,3})?)\]")
                last_ts = -1.0
                for ln in lines:
                    m = ts_re.match(ln.strip())
                    if m:
                        last_ts = max(last_ts, int(m.group(1)) * 60.0 + float(m.group(2)))
                if last_ts > media_duration_sec + 10.0:
                    return {
                        "status": "Perlu Cek",
                        "hallucination": "0",
                        "hallucination_reason": "",
                        "repair_reason": f"Durasi LRC ({last_ts:.1f}s) melebihi durasi media ({media_duration_sec:.1f}s)",
                        "valid": "0",
                    }
            except OSError:
                pass

    return {
        "status": "Optimal",
        "hallucination": "0",
        "hallucination_reason": "",
        "repair_reason": "",
        "valid": "1",
    }


class LibraryIndex:
    """Cache in-memory untuk hasil pemindaian folder agar pencarian & filter instan."""

    def __init__(self):
        self._items: List[Dict[str, str]] = []
        self._model_overrides: Dict[str, str] = {}

    def set_items(self, items: List[Dict[str, str]]) -> None:
        """Memperbarui index in-memory sambil mempertahankan override model manual."""
        self._items = []
        for it in items:
            row = dict(it)
            key = os.path.abspath(row.get("path", ""))
            if key in self._model_overrides:
                row["model_override"] = self._model_overrides[key]
            row["quality_bucket"] = classify_quality_bucket(row)
            self._items.append(row)

    @property
    def all_items(self) -> List[Dict[str, str]]:
        return self._items

    def __len__(self) -> int:
        return len(self._items)

    def get_counts(self) -> Dict[str, int]:
        counts = {"all": len(self._items), "ready": 0, "check": 0, "clean": 0}
        for it in self._items:
            bucket = classify_quality_bucket(it)
            if bucket in counts:
                counts[bucket] += 1
        return counts

    def get_average_tempo(self) -> Optional[float]:
        tempos = []
        for it in self._items:
            try:
                val = float(it.get("tempo_val", "0") or 0.0)
                if val > 0:
                    tempos.append(val)
            except ValueError:
                continue
        if not tempos:
            return None
        return sum(tempos) / len(tempos)

    def filter_items(self, chip: str = "all", query: str = "") -> List[Dict[str, str]]:
        """Menyaring index dari memori (0 disk I/O)."""
        q = query.strip().lower()
        results: List[Dict[str, str]] = []
        for it in self._items:
            if chip != "all" and classify_quality_bucket(it) != chip:
                continue
            if q:
                haystack = " ".join(
                    (
                        it.get("filename", ""),
                        it.get("path", ""),
                        it.get("media_status", ""),
                        it.get("genre", ""),
                        it.get("model_reason", ""),
                        it.get("repair_reason", ""),
                        it.get("status", ""),
                    )
                ).lower()
                if q not in haystack:
                    continue
            results.append(it)
        return results

    def set_model_override(self, file_path: str, model: str) -> None:
        """Mengatur override model manual ('', 'small', atau 'large-v3-turbo') untuk satu file."""
        key = os.path.abspath(file_path)
        clean_model = model.strip().lower()
        if clean_model not in (MODEL_SMALL, MODEL_TURBO, "skip"):
            self._model_overrides.pop(key, None)
            clean_model = ""
        else:
            self._model_overrides[key] = clean_model

        for it in self._items:
            if os.path.abspath(it.get("path", "")) == key:
                it["model_override"] = clean_model
                break

    def get_override_map(self) -> Dict[str, str]:
        """Mengembalikan peta override {abs_path: model} untuk BatchProcessWorker."""
        mapping: Dict[str, str] = {}
        for it in self._items:
            ov = it.get("model_override", "").strip().lower()
            if ov in (MODEL_SMALL, MODEL_TURBO, "skip"):
                mapping[it["path"]] = ov
                if it.get("media_path"):
                    mapping[it["media_path"]] = ov
        return mapping

    def set_ignore_hallucination(self, file_path: str, ignored: bool) -> None:
        """Memperbarui status override Tandai OK pada in-memory index."""
        key = os.path.abspath(file_path)
        for it in self._items:
            if os.path.abspath(it.get("path", "")) != key:
                continue
            if ignored:
                it["ignore_hallucination"] = "1"
                it["hallucination"] = "0"
                it["hallucination_reason"] = ""
                it["repair_reason"] = ""
                if it.get("status") in ("Perlu Cek", "Needs Check", "Perlu Repair", "Needs Repair", "Belum Diproses"):
                    it["status"] = "Optimal"
            else:
                it["ignore_hallucination"] = "0"
                bad_hal, hal_reason = detect_file_hallucination(it.get("path", ""))
                if bad_hal:
                    it["hallucination"] = "1"
                    it["hallucination_reason"] = hal_reason
                    it["repair_reason"] = f"Halusinasi: {hal_reason}"
                    it["status"] = "Perlu Cek"
            it["quality_bucket"] = classify_quality_bucket(it)
            break

    def update_item_status(
        self,
        file_path: str,
        new_path: str,
        new_status: str,
        has_backup: bool,
        mode: str = "lyrics",
    ) -> None:
        """Memperbarui status satu baris langsung di in-memory index setelah selesai diproses."""
        abs_old = os.path.abspath(file_path)
        for it in self._items:
            if os.path.abspath(it.get("path", "")) == abs_old:
                it["status"] = new_status
                if new_path and os.path.exists(new_path):
                    it["path"] = new_path
                    it["filename"] = os.path.basename(new_path)
                if has_backup:
                    it["has_backup"] = "1"
                if new_status in ("Optimal", "GPU Aligned", "Generated", "Di-generate Ulang", "Regenerated"):
                    target_path = it.get("path", "")
                    it["hallucination"] = "0"
                    it["hallucination_reason"] = ""
                    it["repair_reason"] = ""
                    if target_path and os.path.isfile(target_path) and has_valid_lrc_timestamps(target_path):
                        mtime_ns, fsize = get_file_signature(target_path)
                        chash = compute_file_hash(target_path)
                        it["aligned_verified"] = "1"
                        it["verified_mtime_ns"] = str(mtime_ns)
                        it["verified_hash"] = chash
                        try:
                            cache_now = load_library_cache()
                            p_key = os.path.abspath(target_path)
                            entry = cache_now.get(p_key)
                            if not isinstance(entry, dict):
                                ext = os.path.splitext(target_path)[1].lower()
                                entry_mode = "lyrics" if ext == ".lrc" or mode == "lyrics" else "movie"
                                entry = {"mtime_ns": mtime_ns, "size": fsize, "mode": entry_mode, "data": {}}
                            entry["mtime_ns"] = mtime_ns
                            entry["size"] = fsize
                            if os.path.splitext(target_path)[1].lower() == ".lrc":
                                entry["mode"] = "lyrics"
                            elif mode == "movie":
                                entry["mode"] = "movie"
                            edata = entry.setdefault("data", {})
                            edata["aligned_verified"] = "1"
                            edata["verified_mtime_ns"] = str(mtime_ns)
                            edata["verified_hash"] = chash
                            edata["hallucination"] = "0"
                            edata["hallucination_reason"] = ""
                            edata["status"] = new_status
                            cache_now[p_key] = entry
                            save_library_cache(cache_now)
                        except OSError:
                            pass
                it["quality_bucket"] = classify_quality_bucket(it)
                break
