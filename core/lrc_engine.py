"""
Pemroses Enhanced LRC untuk pemutar musik Fooyin:
- Deteksi file yang sudah bilingual agar tidak terjadi duplikasi
- Perhitungan median kecepatan vokal (rentang 16.0 - 30.0 kar/detik)
- Penyisipan timestamp per kata <mm:ss.xx> yang monotonik (w_start >= line_start)
- Penutup timestamp di akhir kata terakhir & baris kosong penutup di akhir lagu
- Format baris terjemahan: [mm:ss.xx] (Teks terjemahan) tanpa tag waktu tambahan atau \u200b
- Pemindaian rekursif folder musik termasuk deteksi file audio tanpa .lrc
"""

import os
import re
import statistics
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Literal, Optional, Tuple

from .backup_manager import BackupManager, decode_text_bytes, encoding_for_raw
from .translator import MultiProviderTranslator, norm_banding

LINE_PATTERN = re.compile(r"^((?:\[\d{2}:\d{2}\.\d{2,3}\])+)\s*(.*)$")
SINGLE_TS_PATTERN = re.compile(r"\[(\d{2}):(\d{2})\.(\d{2,3})\]")
VOCAL_PREFIX_PATTERN = re.compile(r"^v\d+\s*:\s*", re.IGNORECASE)
WORD_TS_PATTERN = re.compile(r"<\d{2}:\d{2}\.\d{2,3}>\s*")
OFFSET_TAG_PATTERN = re.compile(r"^\[offset\s*:\s*([+-]?\d+)\s*\]$", re.IGNORECASE)
TAG_MARKER_GPU = "[re:stable-ts]"
SKIP_WORDS = {"♪", "...", "instrumental", "music"}
AUDIO_EXTENSIONS = (".flac", ".mp3", ".m4a", ".opus", ".ogg", ".wav")
STATUS_NO_TEXT = "Siap Generate"
LRCProfile = Literal[
    "bilingual_lengkap",
    "lrc_standar",
    "karaoke_bersih",
    "fooyin",
    "standard",
    "karaoke_clean",
]


OUTPUT_PROFILE_PRESETS: Dict[str, str] = {
    "universal": "LRC Kompatibel Universal",
    "enhanced_karaoke": "Enhanced LRC Karaoke",
    "srt": "SRT Video Standar",
    "ass": "ASS Karaoke Video",
}


@dataclass(slots=True)
class LyricWord:
    """Satu kata lirik dalam model data internal tunggal (detik absolut)."""
    text: str
    start: float
    end: float


@dataclass(slots=True)
class LyricLine:
    """Satu baris lirik dalam model data internal tunggal (1 baris = 1 timestamp awal)."""
    start: float
    words: List[LyricWord] = field(default_factory=list)
    translation: str = ""

    @property
    def plain_text(self) -> str:
        return " ".join(w.text for w in self.words if w.text).strip()


def export_universal_lrc(
    lines: List[LyricLine],
    *,
    profile: str = "universal",
    offset_ms: int = 0,
    include_closing_word_tag: bool = False,
    emit_zero_offset_header: bool = True,
    headers: Optional[List[str]] = None,
) -> str:
    """
    Mengekspor model data internal tunggal (LyricLine/LyricWord) ke .lrc:
    - UTF-8 tanpa BOM, line ending LF seragam
    - Presisi 2 digit sentidetik (.xx)
    - Offset baking default: offset ditanam ke semua timestamp baris & kata,
      lalu header ditulis [offset:0] (atau dihilangkan bila emit_zero_offset_header=False)
    - Satu baris = satu timestamp awal (tanpa multi-timestamp [t1][t2])
    - Monoton naik & tidak pernah < 00:00.00
    - Tag penutup kosong <mm:ss.xx> di akhir baris NONAKTIF secara default
    """
    norm_prof = normalisasi_profil_lrc(profile)
    out: List[str] = []
    for hdr in (headers or []):
        clean_h = hdr.strip()
        if not clean_h or OFFSET_TAG_PATTERN.match(clean_h):
            continue
        out.append(clean_h)
    if emit_zero_offset_header:
        out.append("[offset:0]")

    sorted_lines = sorted(lines, key=lambda ln: max(0.0, float(ln.start)))
    prev_line_s = 0.0
    for ln in sorted_lines:
        baked_line_s = max(0.0, apply_lrc_offset(float(ln.start), offset_ms), prev_line_s)
        prev_line_s = baked_line_s
        ts_baris = format_baris_ts(baked_line_s)

        if norm_prof == "lrc_standar" or not ln.words:
            body = ln.plain_text
        else:
            prev_word_s = baked_line_s
            word_parts: List[str] = []
            last_end_s = baked_line_s
            for w in ln.words:
                w_text = (w.text or "").strip()
                if not w_text:
                    continue
                ws = max(baked_line_s, apply_lrc_offset(float(w.start), offset_ms), prev_word_s)
                we = max(ws, apply_lrc_offset(float(w.end), offset_ms))
                prev_word_s = ws
                last_end_s = max(last_end_s, we)
                word_parts.append(f"{format_kata_ts(ws)}{w_text}")
            if word_parts and include_closing_word_tag:
                word_parts[-1] = f"{word_parts[-1]}{format_kata_ts(last_end_s)}"
            body = " ".join(word_parts)

        out.append(f"{ts_baris} {body}" if body else ts_baris)
        if ln.translation and ln.translation.strip():
            tr_txt = format_baris_terjemahan(ln.translation, baked_line_s, norm_prof)
            if tr_txt:
                out.append(f"{ts_baris} {tr_txt}")

    return ("\n".join(out) + "\n") if out else ""


def normalisasi_profil_lrc(profile: str) -> Literal["bilingual_lengkap", "lrc_standar", "karaoke_bersih"]:
    """Mengubah nama lama, preset ringkas, atau nama kode menjadi profil LRC internal."""
    if profile in ("fooyin", "bilingual_lengkap"):
        return "bilingual_lengkap"
    if profile in ("standard", "lrc_standar", "universal"):
        return "lrc_standar"
    if profile in ("karaoke_clean", "karaoke_bersih", "enhanced_karaoke"):
        return "karaoke_bersih"
    return "bilingual_lengkap"


def format_lrc_metadata_headers(
    title: str = "",
    artist: str = "",
    duration_sec: float = 0.0,
) -> List[str]:
    """Membuat header metadata LRC aman ([ti:...], [ar:...], [length:mm:ss])."""
    headers: List[str] = []
    clean_title = (title or "").replace("[", "(").replace("]", ")").strip()
    clean_artist = (artist or "").replace("[", "(").replace("]", ")").strip()
    if clean_title:
        headers.append(f"[ti:{clean_title}]\n")
    if clean_artist:
        headers.append(f"[ar:{clean_artist}]\n")
    if duration_sec and duration_sec > 0:
        total_sec = int(round(duration_sec))
        mins, secs = divmod(total_sec, 60)
        headers.append(f"[length:{mins:02d}:{secs:02d}]\n")
    return headers


def parse_lrc_offset_ms(lines: List[str]) -> int:
    """
    Membaca nilai [offset:+/-ms] dari header file LRC.
    Sesuai konvensi LRC: nilai positif menggeser lirik lebih cepat (tampil lebih awal).
    """
    offset_ms = 0
    for line in lines:
        m = OFFSET_TAG_PATTERN.match(line.strip())
        if m:
            try:
                offset_ms = int(m.group(1))
            except ValueError:
                pass
    return offset_ms


def format_lrc_offset_tag(offset_ms: int) -> str:
    """Memformat tag [offset:+/-ms] dengan tanda eksplisit agar konsisten saat ditulis ulang."""
    val = int(round(offset_ms))
    return f"[offset:+{val}]" if val >= 0 else f"[offset:{val}]"


def apply_lrc_offset(seconds: float, offset_ms: int) -> float:
    """Menerapkan offset LRC ke timestamp detik (positif = lebih awal, negatif = lebih lambat)."""
    return max(0.0, seconds - (offset_ms / 1000.0))


def parse_detik(ts_str: str) -> Optional[float]:
    """Mengonversi '[mm:ss.xx]' menjadi nilai detik (float)."""
    m = SINGLE_TS_PATTERN.search(ts_str)
    if not m:
        return None
    menit = int(m.group(1))
    detik = int(m.group(2))
    fraksi = m.group(3)
    sub = int(fraksi) / (1000.0 if len(fraksi) == 3 else 100.0)
    return menit * 60.0 + detik + sub


def format_baris_ts(total_detik: float) -> str:
    """Memformat detik ke '[mm:ss.xx]'."""
    centi_total = int(round(max(0.0, total_detik) * 100))
    menit, sisa = divmod(centi_total, 6000)
    detik, centi = divmod(sisa, 100)
    return f"[{menit:02d}:{detik:02d}.{centi:02d}]"


def format_kata_ts(total_detik: float) -> str:
    """Memformat detik ke '<mm:ss.xx>' untuk karaoke per kata di Fooyin."""
    centi_total = int(round(max(0.0, total_detik) * 100))
    menit, sisa = divmod(centi_total, 6000)
    detik, centi = divmod(sisa, 100)
    return f"<{menit:02d}:{detik:02d}.{centi:02d}>"


def hitung_kecepatan_vokal(daftar_waktu_dan_teks: List[Tuple[Optional[float], str]]) -> float:
    """
    Memperkirakan median kecepatan vokal lagu (karakter/detik)
    dalam rentang 16.0 hingga 30.0 kar/detik untuk kompensasi lagu cepat.
    """
    laju_sampel: List[float] = []
    for i in range(len(daftar_waktu_dan_teks) - 1):
        t1, teks1 = daftar_waktu_dan_teks[i]
        t2, _ = daftar_waktu_dan_teks[i + 1]
        if t1 is not None and t2 is not None and teks1:
            selisih = t2 - t1
            if 0.4 <= selisih <= 8.0:
                laju_sampel.append(len(teks1) / (selisih * 0.85))

    if not laju_sampel:
        return 21.0

    median_laju = statistics.median(laju_sampel)
    return max(16.0, min(30.0, median_laju))


def compute_actual_chars_per_sec(
    daftar_waktu_dan_teks: List[Tuple[Optional[float], str]]
) -> Optional[float]:
    """
    Menghitung kepadatan karakter aktual (kar/dtk) langsung dari isi lirik bersih
    dibagi rentang durasi timestamp aktif tanpa clamping buatan ke 16.0.
    Mengembalikan None bila durasi aktif tidak tersedia.
    """
    valid = [(float(t), WORD_TS_PATTERN.sub("", txt).strip()) for t, txt in daftar_waktu_dan_teks if t is not None and txt]
    valid = [(t, txt) for t, txt in valid if txt]
    if len(valid) < 2:
        return None
    valid.sort(key=lambda x: x[0])
    active_span = valid[-1][0] - valid[0][0]
    if active_span < 1.0:
        return None
    total_chars = sum(len(re.sub(r"\s+", " ", txt).strip()) for _, txt in valid[:-1])
    if total_chars <= 0:
        return None
    return total_chars / active_span


def hitung_durasi_baris(
    teks_bersih: str,
    t_start: float,
    t_next: Optional[float],
    kecepatan_vokal: float = 21.0,
    is_baris_terakhir: bool = False,
) -> float:
    """Menghitung durasi vokal baris secara proporsional terhadap tempo lagu."""
    estimasi_tempo = len(teks_bersih) / kecepatan_vokal
    if is_baris_terakhir or t_next is None or t_next <= t_start:
        return max(0.9, min(2.6, estimasi_tempo))

    selisih = t_next - t_start
    batas_atas_baris = max(0.45, selisih - 0.15)
    return max(0.45, min(batas_atas_baris, estimasi_tempo))


def sisipkan_timestamp_kata(
    teks_asli: str,
    t_start: Optional[float],
    t_next: Optional[float],
    kecepatan_vokal: float = 21.0,
    is_baris_terakhir: bool = False,
    paksa_hitung_ulang: bool = True,
    profile: LRCProfile = "bilingual_lengkap",
    include_closing_word_tag: Optional[bool] = None,
) -> str:
    """
    Menyisipkan timestamp kata sesuai profil output LRC.
    """
    if not teks_asli or t_start is None:
        return teks_asli

    if paksa_hitung_ulang:
        teks_asli = WORD_TS_PATTERN.sub("", teks_asli).replace("\u200b", "").strip()
    elif WORD_TS_PATTERN.search(teks_asli) or "\u200b" in teks_asli:
        teks_asli = WORD_TS_PATTERN.sub("", teks_asli).replace("\u200b", "").strip()

    profile_name = normalisasi_profil_lrc(profile)
    if profile_name == "lrc_standar":
        return teks_asli
    kata_list = teks_asli.split()
    if not kata_list:
        return teks_asli
    durasi = hitung_durasi_baris(
        teks_asli, t_start, t_next, kecepatan_vokal, is_baris_terakhir
    )
    bobot = [max(1, len(re.sub(r"\W", "", k))) for k in kata_list]
    total_bobot = sum(bobot)
    # Universal Enhanced LRC: selalu jaga w_start >= line_start
    waktu_sekarang = max(0.0, t_start)

    hasil_kata: List[str] = []
    prev_written = max(0.0, t_start)
    for idx, (kata, b) in enumerate(zip(kata_list, bobot)):
        waktu_sekarang = max(waktu_sekarang, t_start, prev_written)
        hasil_kata.append(f"{format_kata_ts(waktu_sekarang)}{kata}")
        prev_written = waktu_sekarang
        next_time = waktu_sekarang + durasi * (b / total_bobot)
        if profile_name == "karaoke_bersih":
            next_time = max(next_time, waktu_sekarang + 0.02)
        waktu_sekarang = max(next_time, prev_written)

    emit_close = include_closing_word_tag
    if emit_close is None:
        emit_close = (profile_name == "bilingual_lengkap")
    if emit_close:
        end_time = max(waktu_sekarang, t_start + 0.02)
        hasil_kata[-1] = f"{hasil_kata[-1]}{format_kata_ts(end_time)}"
    return " ".join(hasil_kata)


def format_baris_terjemahan(
    teks: str,
    t_start: Optional[float],
    profile: LRCProfile = "bilingual_lengkap",
) -> str:
    """
    Membungkus terjemahan dalam kurung (...) bersih tanpa tag <mm:ss.xx> maupun \u200b
    agar Fooyin merendernya dengan LineFont (16pt) yang seragam dengan lirik utama.
    """
    del t_start, profile
    bersih = WORD_TS_PATTERN.sub("", teks).replace("\u200b", "").strip()
    if not bersih:
        return ""
    if not (bersih.startswith("(") and bersih.endswith(")")):
        bersih = f"({bersih})"
    return bersih


def sudah_bilingual(lines: List[str]) -> bool:
    """Mendeteksi apakah file LRC sudah berisi baris asli + baris terjemahan."""
    ts_list: List[str] = []
    parsed: List[Tuple[Optional[float], str]] = []
    for line in lines:
        m = LINE_PATTERN.match(line.strip())
        if m and m.group(2).strip():
            ts_list.append(m.group(1))
            parsed.append((parse_detik(m.group(1)), m.group(2).strip()))
    duplikat = len(ts_list) - len(set(ts_list))
    if len(ts_list) > 0 and duplikat >= max(3, len(ts_list) // 4):
        return True

    pasangan_offset = 0
    for (t_curr, _text_curr), (t_next, text_next) in zip(parsed, parsed[1:]):
        if t_curr is None or t_next is None:
            continue
        clean_next = WORD_TS_PATTERN.sub("", text_next).replace("\u200b", "").strip()
        if (
            clean_next.startswith("(")
            and clean_next.endswith(")")
            and len(clean_next) > 2
            and 0.0 <= t_next - t_curr <= 0.05
        ):
            pasangan_offset += 1
    if len(parsed) <= 2:
        return pasangan_offset >= 1
    return pasangan_offset >= max(2, len(parsed) // 4)


def format_closing_timestamp(candidate: float, previous: Optional[float] = None) -> str:
    """Membentuk timestamp penutup yang monotonik tanpa mundur atau duplikat."""
    result = max(0.0, candidate)
    if previous is not None:
        result = max(result, previous + 0.01)
    return format_baris_ts(result)


def cari_audio_pendamping(lrc_path: str) -> Optional[str]:
    """
    Mencari file audio (.flac/.mp3/dll) dengan nama dasar identik di folder yang sama.
    Mendukung pencocokan case-insensitive agar aman di filesystem Linux.
    """
    folder = os.path.dirname(os.path.abspath(lrc_path))
    stem_target = os.path.splitext(os.path.basename(lrc_path))[0].lower()

    # Pencocokan cepat jalur langsung
    base, _ = os.path.splitext(lrc_path)
    for ext in AUDIO_EXTENSIONS:
        for kandidat in (base + ext, base + ext.upper()):
            if os.path.exists(kandidat):
                return kandidat

    # Fallback case-insensitive di folder yang sama
    try:
        for entry in os.scandir(folder):
            if not entry.is_file():
                continue
            name_stem, ext = os.path.splitext(entry.name)
            if name_stem.lower() == stem_target and ext.lower() in AUDIO_EXTENSIONS:
                return entry.path
    except OSError:
        pass
    return None


def deteksi_bahasa_teks_cepat(gabungan: str) -> str:
    """Deteksi cepat bahasa dari aksara/kosakata untuk tampilan tabel antrean."""
    if re.search(r"[\u3040-\u309f\u30a0-\u30ff]", gabungan):
        return "JA"
    if re.search(r"[\uac00-\ud7af\u1100-\u11ff]", gabungan):
        return "KO"
    if re.search(r"[\u4e00-\u9fff]", gabungan):
        return "ZH"
    if re.search(r"[\u0400-\u04ff]", gabungan):
        return "RU"

    kata = set(re.findall(r"[a-zA-Z']+", gabungan.lower()))
    kata_id = {"yang", "dan", "aku", "kamu", "tidak", "cinta", "hati", "kita", "rindu"}
    kata_en = {"the", "and", "you", "love", "heart", "never", "world", "night", "with"}
    if len(kata & kata_id) > len(kata & kata_en) and len(kata & kata_id) >= 2:
        return "ID"
    if len(kata & kata_en) >= 2:
        return "EN"
    return "AUTO"


def cek_drift_lrc(lrc_path: str, backup_path: Optional[str] = None) -> Tuple[bool, str]:
    """
    Memeriksa apakah file LRC mengalami penumpukan >= 3 baris pada detik berdekatan (< 0.08s)
    atau bergeser > 2.5 detik dibandingkan file cadangan aslinya.
    """
    try:
        with open(lrc_path, "rb") as f:
            lines = decode_text_bytes(f.read()).splitlines()
    except OSError:
        return False, ""

    kelompok: Dict[str, List[str]] = {}
    urutan: List[str] = []
    for line in lines:
        m = LINE_PATTERN.match(line.strip())
        if not m:
            continue
        teks = WORD_TS_PATTERN.sub("", m.group(2)).replace("\u200b", "").strip()
        for mm, ss, xx in SINGLE_TS_PATTERN.findall(m.group(1)):
            ts = f"[{mm}:{ss}.{xx}]"
            if ts not in kelompok:
                kelompok[ts] = []
                urutan.append(ts)
            if teks:
                kelompok[ts].append(teks)

    waktu_berisi = [
        parse_detik(ts) for ts in urutan if kelompok[ts] and parse_detik(ts) is not None
    ]
    if len(waktu_berisi) < 3:
        return False, ""

    tumpuk = 1
    for i in range(1, len(waktu_berisi)):
        if abs(waktu_berisi[i] - waktu_berisi[i - 1]) < 0.08:
            tumpuk += 1
            if tumpuk >= 3:
                return True, f"Menumpuk di {format_baris_ts(waktu_berisi[i])}"
        else:
            tumpuk = 1

    if backup_path and os.path.exists(backup_path):
        try:
            with open(backup_path, "rb") as f:
                bak_lines = decode_text_bytes(f.read()).splitlines()
            waktu_bak: List[float] = []
            seen_ts = set()
            for line in bak_lines:
                m = LINE_PATTERN.match(line.strip())
                if m and m.group(2).strip():
                    for mm, ss, xx in SINGLE_TS_PATTERN.findall(m.group(1)):
                        ts = f"[{mm}:{ss}.{xx}]"
                        if ts not in seen_ts:
                            seen_ts.add(ts)
                            dt = parse_detik(ts)
                            if dt is not None:
                                waktu_bak.append(dt)
            if len(waktu_bak) == len(waktu_berisi):
                bergeser = sum(
                    1 for tc, tb in zip(waktu_berisi, waktu_bak) if abs(tc - tb) > 2.5
                )
                if bergeser >= 2:
                    return True, f"{bergeser} baris bergeser > 2.5 dtk"
        except OSError:
            pass

    return False, ""


def inspect_lrc_file(lrc_path: str, backup_mgr: BackupManager, base_folder: str) -> Dict[str, str]:
    """Mengambil ringkasan metadata, media pendamping, tempo, dan status file LRC."""
    with open(lrc_path, "rb") as f:
        lines = decode_text_bytes(f.read()).splitlines()

    audio_path = cari_audio_pendamping(lrc_path)
    media_status = (
        f"{os.path.splitext(audio_path)[1].lower()} ditemukan"
        if audio_path
        else "Audio tidak ada"
    )

    sampel: List[Tuple[Optional[float], str]] = []
    seen = set()
    teks_gabungan: List[str] = []
    has_gpu_tag = any(line.strip().lower() == TAG_MARKER_GPU for line in lines)
    has_word_tags = False

    for line in lines:
        clean = line.strip()
        if "<" in clean and ">" in clean and WORD_TS_PATTERN.search(clean):
            has_word_tags = True
        m = LINE_PATTERN.match(clean)
        if m:
            ts = m.group(1)
            raw_txt = m.group(2).strip()
            polos = WORD_TS_PATTERN.sub("", raw_txt).replace("\u200b", "").strip()
            if polos and ts not in seen:
                seen.add(ts)
                sampel.append((parse_detik(ts), polos))
                teks_gabungan.append(polos)

    kecepatan_aktual = compute_actual_chars_per_sec(sampel)
    lang = deteksi_bahasa_teks_cepat("\n".join(teks_gabungan))
    bilingual = sudah_bilingual(lines)
    backup_path = backup_mgr.get_backup_path(lrc_path, base_folder)
    perlu_repair, alasan_repair = cek_drift_lrc(lrc_path, backup_path)

    if perlu_repair:
        status = "Perlu Repair"
    elif has_gpu_tag:
        status = "GPU Aligned"
    elif bilingual and has_word_tags:
        status = "Optimal"
    else:
        status = "Belum Diproses"

    return {
        "path": lrc_path,
        "filename": os.path.basename(lrc_path),
        "media_path": audio_path or "",
        "media_status": media_status,
        "lang_tempo": (
            f"{lang} • {kecepatan_aktual:.1f} kar/dtk"
            if kecepatan_aktual is not None
            else f"{lang} • —"
        ),
        "tempo_val": f"{kecepatan_aktual:.1f}" if kecepatan_aktual is not None else "0",
        "status": status,
        "repair_reason": alasan_repair,
        "has_backup": "1" if os.path.exists(backup_path) else "0",
        "item_type": "lrc",
    }


def inspect_audio_without_lrc(audio_path: str) -> Dict[str, str]:
    """Membuat entri tabel untuk file audio yang belum memiliki pasangan .lrc."""
    ext = os.path.splitext(audio_path)[1].lower()
    return {
        "path": audio_path,
        "filename": os.path.basename(audio_path),
        "media_path": audio_path,
        "media_status": f"{ext} siap transkripsi",
        "lang_tempo": "Belum Ada Teks",
        "tempo_val": "0",
        "status": STATUS_NO_TEXT,
        "repair_reason": "File .lrc belum tersedia — siap di-generate dengan Whisper",
        "has_backup": "0",
        "item_type": "audio_missing_lrc",
    }


def scan_lyrics_directory(
    base_folder: str,
    backup_manager: BackupManager,
    filter_text: str = "",
    stop_event: Optional[threading.Event] = None,
) -> List[Dict[str, str]]:
    """
    Memindai folder musik secara rekursif untuk menemukan:
    1. Seluruh file .lrc (dipasangkan dengan audio pendampingnya)
    2. Seluruh file audio (.flac/.mp3/.m4a/.opus/.ogg/.wav) yang belum memiliki .lrc
    """
    results: List[Dict[str, str]] = []
    if not os.path.isdir(base_folder):
        return results

    filter_q = filter_text.strip().lower()
    backup_root = os.path.abspath(backup_manager.get_backup_root(base_folder))

    for root, _, filenames in os.walk(base_folder):
        if stop_event and stop_event.is_set():
            break
        if os.path.abspath(root).startswith(backup_root):
            continue

        sorted_names = sorted(filenames)
        lrc_stems_lower = {
            os.path.splitext(fname)[0].lower()
            for fname in sorted_names
            if fname.lower().endswith(".lrc")
        }

        for fname in sorted_names:
            if stop_event and stop_event.is_set():
                break
            full = os.path.join(root, fname)
            if filter_q and filter_q not in full.lower():
                continue

            low_name = fname.lower()
            if low_name.endswith((".tmp", ".part", ".bak")) or ".bak." in low_name or ".restore." in low_name:
                continue
            stem, ext = os.path.splitext(fname)
            ext_lower = ext.lower()
            if ext_lower == ".lrc":
                results.append(inspect_lrc_file(full, backup_manager, base_folder))
            elif ext_lower in AUDIO_EXTENSIONS and stem.lower() not in lrc_stems_lower:
                results.append(inspect_audio_without_lrc(full))

    return results


class LRCEngine:
    """Mesin pemroses terjemahan bilingual dan penyelarasan waktu LRC berbasis tempo."""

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

    def process_file(
        self,
        lrc_path: str,
        base_folder: str,
        enable_bilingual: bool = True,
        target_only: bool = False,
        enable_word_sync: bool = True,
        source_lang: str = "auto",
        target_lang: str = "id",
        create_backup: bool = True,
        stop_check: Optional[Callable[[], bool]] = None,
        profile: LRCProfile = "bilingual_lengkap",
        keep_closing_blank: bool = True,
    ) -> bool:
        """
        Memproses satu file .lrc untuk terjemahan bilingual & penyisipan
        timestamp karaoke per kata berbasis kecepatan vokal.
        """
        profile = normalisasi_profil_lrc(profile)
        nama = os.path.basename(lrc_path)
        with open(lrc_path, "rb") as f:
            mentah = f.read()
        enc = encoding_for_raw(mentah)
        lines = decode_text_bytes(mentah).splitlines()

        if target_only:
            changed = False
            output_lines: List[str] = []
            for line in lines:
                clean = line.strip()
                match = LINE_PATTERN.match(clean)
                if not match:
                    output_lines.append(line)
                    continue
                timestamp = match.group(1)
                body = match.group(2).strip()
                parts = re.split(r"\s*\\N\s*|\n", body)
                if len(parts) == 2:
                    source = parts[0].strip()
                    target = parts[1].strip()
                    if source and target:
                        if target.startswith("(") and target.endswith(")") and not target.startswith("(-"):
                            target = target[1:-1].strip()
                        body = target
                        changed = True
                elif body.startswith("(") and body.endswith(")") and "\n" not in body:
                    body = body
                output_lines.append(f"{timestamp} {body}")

            if changed:
                self.backup_manager.atomic_write_lines(
                    lrc_path,
                    [ln + "\n" for ln in output_lines],
                    encoding="utf-8",
                    base_folder=base_folder,
                    create_backup=create_backup,
                )
                self._log(f"[SELESAI TARGET ONLY] {nama}")
                return True

        if sudah_bilingual(lines):
            return self._rapikan_bilingual_eksisting(
                lrc_path,
                lines,
                enc,
                base_folder,
                enable_word_sync=enable_word_sync,
                create_backup=create_backup,
                profile=profile,
                keep_closing_blank=keep_closing_blank,
            )

        meta_header: List[str] = []
        entri_lirik: List[Tuple[Optional[float], str, str, str]] = []

        offset_ms = parse_lrc_offset_ms(lines)
        for line in lines:
            clean = line.strip()
            m = LINE_PATTERN.match(clean)
            if m:
                semua_ts = SINGLE_TS_PATTERN.findall(m.group(1))
                teks_asli = VOCAL_PREFIX_PATTERN.sub("", m.group(2).strip()).strip()
                teks_bersih = WORD_TS_PATTERN.sub("", teks_asli).strip()
                for mm, ss, xx in semua_ts:
                    ts_raw = f"[{mm}:{ss}.{xx}]"
                    t_raw = parse_detik(ts_raw)
                    if t_raw is not None and offset_ms != 0:
                        t_detik = apply_lrc_offset(t_raw, offset_ms)
                        ts_tunggal = format_baris_ts(t_detik)
                    else:
                        t_detik = t_raw
                        ts_tunggal = ts_raw
                    entri_lirik.append((t_detik, ts_tunggal, teks_asli, teks_bersih))
            elif clean and clean.startswith("["):
                if OFFSET_TAG_PATTERN.match(clean):
                    # Offset sudah diaplikasikan langsung ke timestamp baris, reset ke 0
                    # agar pemutar tidak menerapkan offset dua kali.
                    continue
                meta_header.append(clean)

        entri_lirik.sort(key=lambda x: (x[0] is None, x[0] if x[0] is not None else 0.0))
        sampel_tempo = [(t, tb) for t, _, _, tb in entri_lirik if t is not None and tb]
        kecepatan_vokal = hitung_kecepatan_vokal(sampel_tempo)

        teks_list: List[str] = []
        idx_list: List[int] = []
        for i, (_, _, _, teks_bersih) in enumerate(entri_lirik):
            if (
                teks_bersih
                and teks_bersih.lower() not in SKIP_WORDS
                and re.search(r"\w", teks_bersih)
            ):
                teks_list.append(teks_bersih)
                idx_list.append(i)

        if not teks_list:
            self._log(f"[LEWATI - TIDAK ADA TEKS] {nama}")
            return False

        peta_terjemahan: Dict[int, str] = {}
        if enable_bilingual:
            self._log(f"[TERJEMAH] {nama} ({len(teks_list)} baris, ~{kecepatan_vokal:.1f} kar/dtk)")
            hasil = self.translator.translate_many(
                teks_list,
                sumber=source_lang,
                target_lang=target_lang,
                stop_check=stop_check,
            )
            if len(hasil) != len(idx_list):
                self._log(f"[HENTI AMAN] {nama} dibatalkan sebelum penulisan.")
                return False
            peta_terjemahan = dict(zip(idx_list, hasil))

        baru = [m + "\n" for m in meta_header]
        idx_terakhir_berisi = idx_list[-1]
        t_akhir_terhitung: Optional[float] = None
        waktu_timestamp_sebelumnya: Optional[float] = None

        for i, (t_start, ts, teks_asli, teks_bersih) in enumerate(entri_lirik):
            if t_start is not None:
                waktu_timestamp_sebelumnya = t_start
            is_last_line = i == idx_terakhir_berisi
            t_next: Optional[float] = None
            if not is_last_line:
                for j in range(i + 1, len(entri_lirik)):
                    if (
                        entri_lirik[j][0] is not None
                        and entri_lirik[j][0] > (t_start or 0.0)
                        and entri_lirik[j][3]
                    ):
                        t_next = entri_lirik[j][0]
                        break

            if enable_word_sync:
                teks_asli_kata = sisipkan_timestamp_kata(
                    teks_asli,
                    t_start,
                    t_next,
                    kecepatan_vokal=kecepatan_vokal,
                    is_baris_terakhir=is_last_line,
                    paksa_hitung_ulang=True,
                    profile=profile,
                )
            else:
                teks_asli_kata = WORD_TS_PATTERN.sub("", teks_asli).strip()

            baru.append(f"{ts} {teks_asli_kata}\n" if teks_asli_kata else f"{ts}\n")

            if enable_bilingual:
                indo = peta_terjemahan.get(i, "").strip()
                if indo and norm_banding(indo) != norm_banding(teks_bersih):
                    translation_text = format_baris_terjemahan(indo, t_start, profile)
                    # Timestamp awal kembar agar sorotan tidak berpindah 10ms ke baris terjemahan
                    baru.append(f"{ts} {translation_text}\n")

            if is_last_line and t_start is not None:
                dur = hitung_durasi_baris(
                    teks_bersih, t_start, None, kecepatan_vokal, True
                )
                t_akhir_terhitung = t_start + dur + 0.25

        if (
            profile != "lrc_standar"
            and keep_closing_blank
            and enable_word_sync
            and t_akhir_terhitung is not None
        ):
            baru.append(
                f"{format_closing_timestamp(t_akhir_terhitung, waktu_timestamp_sebelumnya)}\n"
            )

        self.backup_manager.atomic_write_lines(
            lrc_path,
            baru,
            encoding="utf-8",
            base_folder=base_folder,
            create_backup=create_backup,
        )
        self._log(f"[SELESAI] {nama}")
        return True

    def _rapikan_bilingual_eksisting(
        self,
        lrc_path: str,
        lines: List[str],
        enc: str,
        base_folder: str,
        enable_word_sync: bool = True,
        create_backup: bool = True,
        profile: LRCProfile = "bilingual_lengkap",
        keep_closing_blank: bool = True,
    ) -> bool:
        """Memperbarui file LRC bilingual eksisting dengan tempo adaptif & tag penutup."""
        profile = normalisasi_profil_lrc(profile)
        nama = os.path.basename(lrc_path)
        parsed = []
        for line in lines:
            clean = line.strip()
            m = LINE_PATTERN.match(clean)
            if m:
                ts = m.group(1)
                teks = m.group(2).strip()
                parsed.append(("lyric", ts, parse_detik(ts), teks, clean))
            else:
                parsed.append(("meta", None, None, None, clean))

        sampel_tempo: List[Tuple[Optional[float], str]] = []
        kemunculan_awal = set()
        for tipe, ts, t_start, teks, _ in parsed:
            if tipe == "lyric" and t_start is not None and teks:
                kunci = round(t_start, 3)
                if kunci not in kemunculan_awal:
                    kemunculan_awal.add(kunci)
                    teks_polos = WORD_TS_PATTERN.sub("", teks).strip()
                    sampel_tempo.append((t_start, teks_polos))

        kecepatan_vokal = hitung_kecepatan_vokal(sampel_tempo)
        waktu_teks = [t for t, _ in sampel_tempo if t is not None]
        waktu_terakhir_lirik = waktu_teks[-1] if waktu_teks else None

        peta_next: Dict[float, Optional[float]] = {}
        for idx, t in enumerate(waktu_teks):
            peta_next[round(t, 3)] = (
                waktu_teks[idx + 1] if idx + 1 < len(waktu_teks) else None
            )

        baru: List[str] = []
        kemunculan_ts: Dict[object, int] = {}
        ada_perubahan = False
        ada_penutup_kosong = False
        t_akhir_terhitung: Optional[float] = None
        waktu_timestamp_sebelumnya: Optional[float] = None

        for tipe, ts, t_start, teks, raw in parsed:
            if tipe == "lyric" and ts is not None:
                ts_key = round(t_start, 3) if t_start is not None else ts
                urutan = kemunculan_ts.get(ts_key, 0)
                kemunculan_ts[ts_key] = urutan + 1
                waktu_sebelum_baris = waktu_timestamp_sebelumnya
                if t_start is not None:
                    waktu_timestamp_sebelumnya = t_start

                if not teks:
                    if (
                        waktu_terakhir_lirik is not None
                        and t_start is not None
                        and t_start > waktu_terakhir_lirik
                    ):
                        ada_penutup_kosong = True
                    if profile == "lrc_standar" or (
                        profile == "karaoke_bersih" and not keep_closing_blank
                    ):
                        ada_perubahan = True
                        continue
                    if t_start is not None:
                        baris_jadi = format_closing_timestamp(t_start, waktu_sebelum_baris)
                    else:
                        baris_jadi = ts
                elif urutan == 0:
                    is_last_line = (
                        waktu_terakhir_lirik is not None
                        and t_start is not None
                        and abs(t_start - waktu_terakhir_lirik) < 1e-4
                    )
                    t_next = (
                        peta_next.get(round(t_start, 3)) if t_start is not None else None
                    )
                    if enable_word_sync:
                        teks_kata = sisipkan_timestamp_kata(
                            teks,
                            t_start,
                            t_next,
                            kecepatan_vokal=kecepatan_vokal,
                            is_baris_terakhir=is_last_line,
                            paksa_hitung_ulang=True,
                            profile=profile,
                        )
                    else:
                        teks_kata = WORD_TS_PATTERN.sub("", teks).replace("\u200b", "").strip()
                        if profile == "lrc_standar":
                            teks_kata = teks_kata

                    if is_last_line and t_start is not None:
                        teks_polos = WORD_TS_PATTERN.sub("", teks).strip()
                        dur = hitung_durasi_baris(
                            teks_polos, t_start, None, kecepatan_vokal, True
                        )
                        t_akhir_terhitung = t_start + dur + 0.25
                    baris_jadi = f"{ts} {teks_kata}"
                else:
                    teks_terjemahan = format_baris_terjemahan(teks, t_start, profile)
                    baris_jadi = f"{ts} {teks_terjemahan}"

                if baris_jadi != raw:
                    ada_perubahan = True
                baru.append(baris_jadi + "\n")
            else:
                baru.append(raw + "\n")

        if (
            profile != "lrc_standar"
            and keep_closing_blank
            and enable_word_sync
            and not ada_penutup_kosong
            and t_akhir_terhitung is not None
        ):
            baru.append(
                f"{format_closing_timestamp(t_akhir_terhitung, waktu_timestamp_sebelumnya)}\n"
            )
            ada_perubahan = True

        if not ada_perubahan:
            self._log(f"[LEWATI - SUDAH OPTIMAL] {nama}")
            return False

        self.backup_manager.atomic_write_lines(
            lrc_path,
            baru,
            encoding="utf-8",
            base_folder=base_folder,
            create_backup=create_backup,
        )
        self._log(f"[UPDATE TEMPO & KATA AKHIR] {nama} (~{kecepatan_vokal:.1f} kar/dtk)")
        return True
