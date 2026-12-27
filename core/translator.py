"""
Mesin terjemahan multi-provider dengan Circuit Breaker otomatis dan cache JSON atomik.
Mendukung prioritas provider dinamis:
1. bing_batch
2. bing
3. google_chrome
4. google_gtx
5. mymemory
"""

import json
import os
import random
import re
import tempfile
import threading
import time
from typing import Callable, Dict, List, Optional

import requests

CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".config", "synclingo")
os.makedirs(CONFIG_DIR, exist_ok=True)
DEFAULT_CACHE_PATH = os.path.join(CONFIG_DIR, "terjemah_cache.json")
_CACHE_LOCK = threading.RLock()

ALL_PROVIDER_ORDER = [
    "bing_batch",
    "bing",
    "google_chrome",
    "google_gtx",
    "mymemory",
]


def norm_banding(teks: str) -> str:
    """Menormalisasi teks untuk mendeteksi hasil terjemahan yang identik dengan aslinya."""
    return re.sub(r"[^\w\s]", "", teks).strip().lower()


def parse_id_mapped_translation(
    raw_text: str,
    expected_count: int,
    marker_re: Optional[re.Pattern[str]] = None,
) -> Optional[List[str]]:
    """
    Memetakan kembali blok hasil terjemahan berdasarkan ID unik [[SL<n>]] tanpa memecah
    berdasarkan tanda baca atau newline (mencegah pergeseran timestamp baris di bawahnya).
    """
    pat = marker_re or re.compile(r"\[\[SL(\d+)\]\]\s*")
    matches = list(pat.finditer(raw_text or ""))
    if not matches:
        return None
    mapped: Dict[int, str] = {}
    for pos, m in enumerate(matches):
        try:
            item_id = int(m.group(1))
        except ValueError:
            continue
        start = m.end()
        end = matches[pos + 1].start() if pos + 1 < len(matches) else len(raw_text)
        value = " ".join((raw_text[start:end] or "").splitlines()).strip()
        if 0 <= item_id < expected_count:
            mapped[item_id] = value
    if len(mapped) != expected_count:
        return None
    return [mapped[i] for i in range(expected_count)]


class MultiProviderTranslator:
    """Mesin terjemahan tangguh dengan Circuit Breaker dan cache persisten JSON."""

    def __init__(
        self,
        cache_file: str = DEFAULT_CACHE_PATH,
        target_lang: str = "id",
        email_mymemory: str = "",
        log_callback: Optional[Callable[[str], None]] = None,
    ):
        self.cache_file = cache_file
        self.target_lang = target_lang
        self.email_mymemory = email_mymemory
        self.log_callback = log_callback
        self.preferred_provider = "auto"

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0.0.0 Safari/537.36"
                ),
                "Accept-Language": "en-US,en;q=0.9,id;q=0.8",
            }
        )

        self.cooldown_provider: Dict[str, float] = {}
        self.cooldown_reason: Dict[str, str] = {}
        self.bing_auth = {"ig": None, "key": None, "token": None, "exp": 0.0}
        self.cache: Dict[str, str] = self._load_cache()

    def _log(self, msg: str) -> None:
        if self.log_callback:
            self.log_callback(msg)

    def _load_cache(self) -> Dict[str, str]:
        with _CACHE_LOCK:
            try:
                with open(self.cache_file, "r", encoding="utf-8-sig") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return {str(k): str(v) for k, v in data.items()}
            except (OSError, ValueError, UnicodeDecodeError):
                pass
            return {}

    def save_cache(self) -> None:
        """Menyimpan cache terjemahan ke JSON secara atomik (.tmp -> os.replace)."""
        with _CACHE_LOCK:
            target = os.path.abspath(os.path.expanduser(self.cache_file))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            fd, tmp = tempfile.mkstemp(
                dir=os.path.dirname(target),
                prefix=".terjemah_cache.",
                suffix=".tmp",
            )
            os.close(fd)
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(dict(self.cache), f, ensure_ascii=False, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, target)
            except Exception as exc:
                self._log(f"[CACHE] Gagal menyimpan cache atomik: {exc}")
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)

    def set_preferred_provider(self, provider_name: str) -> None:
        """Mengatur prioritas utama provider ('auto' atau nama provider tertentu)."""
        self.preferred_provider = provider_name or "auto"

    def is_provider_active(self, name: str) -> bool:
        """Memeriksa apakah provider sedang tidak berada dalam masa cooldown."""
        return time.time() >= self.cooldown_provider.get(name, 0.0)

    def trip_circuit_breaker(self, name: str, seconds: int = 600, reason: str = "") -> None:
        """Membekukan sementara provider yang terkena limit/CAPTCHA/HTTP error."""
        self.cooldown_provider[name] = time.time() + seconds
        self.cooldown_reason[name] = reason
        self._log(f"[CIRCUIT BREAKER] Provider '{name}' dilewati selama {seconds}s ({reason})")

    def reset_cooldowns(self) -> None:
        """Mereset seluruh cooldown Circuit Breaker secara manual."""
        self.cooldown_provider.clear()
        self.cooldown_reason.clear()
        self.bing_auth = {"ig": None, "key": None, "token": None, "exp": 0.0}

    def get_provider_statuses(self) -> List[Dict[str, str]]:
        """Mengembalikan status aktif/cooldown masing-masing provider untuk UI."""
        now = time.time()
        statuses = []
        for name in ALL_PROVIDER_ORDER:
            exp = self.cooldown_provider.get(name, 0.0)
            if now < exp:
                sisa = int(exp - now)
                statuses.append(
                    {
                        "name": name,
                        "status": f"Cooldown ({sisa}s)",
                        "active": "0",
                        "reason": self.cooldown_reason.get(name, ""),
                    }
                )
            else:
                statuses.append(
                    {
                        "name": name,
                        "status": "Aktif",
                        "active": "1",
                        "reason": "-",
                    }
                )
        return statuses

    def _ordered_providers(self, batch_only: bool = False) -> List[str]:
        base = ["bing_batch"] if batch_only else list(ALL_PROVIDER_ORDER)
        if self.preferred_provider != "auto" and self.preferred_provider in base:
            base.remove(self.preferred_provider)
            base.insert(0, self.preferred_provider)
        return base

    def _get_bing_params(self) -> Dict[str, str]:
        if self.bing_auth["token"] and time.time() < float(self.bing_auth["exp"]):
            return self.bing_auth
        r = self.session.get("https://www.bing.com/translator", timeout=15)
        r.raise_for_status()
        html = r.text
        ig_match = re.search(r'IG:"([A-F0-9]+)"', html)
        abuse_match = re.search(
            r'params_AbusePreventionHelper\s*=\s*\[(\d+),"([^"]+)"', html
        )
        if not ig_match or not abuse_match:
            raise RuntimeError("Token sesi dinamis Bing tidak ditemukan")
        self.bing_auth["ig"] = ig_match.group(1)
        self.bing_auth["key"] = abuse_match.group(1)
        self.bing_auth["token"] = abuse_match.group(2)
        self.bing_auth["exp"] = time.time() + 480
        return self.bing_auth

    def _p_bing_batch(self, daftar_teks: List[str], sumber: str, target_lang: Optional[str] = None) -> List[str]:
        cfg = self._get_bing_params()
        from_lang = "auto-detect" if sumber == "auto" else sumber

        chunks: List[List[str]] = []
        chunk: List[str] = []
        chunk_len = 0
        for t in daftar_teks:
            if chunk and (chunk_len + len(t) + 1 > 900 or len(chunk) >= 25):
                chunks.append(chunk)
                chunk, chunk_len = [], 0
            chunk.append(t)
            chunk_len += len(t) + 1
        if chunk:
            chunks.append(chunk)

        hasil_total: List[str] = []
        id_marker_re = re.compile(r"\[\[SL(\d+)\]\]\s*")
        for idx, c in enumerate(chunks):
            # Ikat setiap baris sumber dengan ID unik agar tidak pernah bergeser
            tagged_lines = [f"[[SL{i}]] {line.replace(chr(10), ' ').strip()}" for i, line in enumerate(c)]
            r = self.session.post(
                "https://www.bing.com/ttranslatev3",
                params={"isVertical": "1", "IG": cfg["ig"], "IID": "translator.5024.1"},
                data={
                    "fromLang": from_lang,
                    "text": "\n".join(tagged_lines),
                    "to": target_lang or self.target_lang,
                    "token": cfg["token"],
                    "key": cfg["key"],
                },
                timeout=20,
            )
            r.raise_for_status()
            data = r.json()
            if isinstance(data, dict) and data.get("ShowCaptcha"):
                raise RuntimeError("Bing meminta CAPTCHA")
            teks_hasil = data[0]["translations"][0]["text"]
            mapped = parse_id_mapped_translation(teks_hasil, len(c), id_marker_re)
            if mapped is None:
                raise ValueError("Pemetaan ID baris Bing batch tidak lengkap")
            hasil_total.extend(mapped)
            if idx + 1 < len(chunks):
                time.sleep(random.uniform(0.7, 1.3))
        return hasil_total

    def _p_bing(self, text: str, sumber: str, target_lang: Optional[str] = None) -> str:
        return self._p_bing_batch([text], sumber, target_lang=target_lang)[0]

    def _p_google_chrome(self, text: str, sumber: str, target_lang: Optional[str] = None) -> str:
        r = self.session.post(
            "https://clients5.google.com/translate_a/t",
            params={"client": "dict-chrome-ex", "sl": sumber, "tl": target_lang or self.target_lang},
            data={"q": text},
            timeout=15,
        )
        r.raise_for_status()
        data = r.json()
        if isinstance(data, list) and data:
            pertama = data[0]
            return str(pertama[0] if isinstance(pertama, list) else pertama).strip()
        raise ValueError("Respons clients5 tidak valid")

    def _p_google_gtx(self, text: str, sumber: str, target_lang: Optional[str] = None) -> str:
        r = self.session.post(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": sumber, "tl": target_lang or self.target_lang, "dt": "t"},
            data={"q": text},
            timeout=15,
        )
        r.raise_for_status()
        return "".join(p[0] for p in r.json()[0] if p[0]).strip()

    def _p_mymemory(self, text: str, sumber: str, target_lang: Optional[str] = None) -> str:
        src = "en" if sumber == "auto" else sumber
        params = {"q": text, "langpair": f"{src}|{target_lang or self.target_lang}"}
        if self.email_mymemory:
            params["de"] = self.email_mymemory
        r = self.session.get(
            "https://api.mymemory.translated.net/get", params=params, timeout=15
        )
        r.raise_for_status()
        j = r.json()
        if str(j.get("responseStatus")) != "200":
            raise RuntimeError(j.get("responseDetails", "MyMemory error"))
        return j["responseData"]["translatedText"].strip()

    def _call_with_retry(self, name: str, fn: Callable, payload, sumber: str, tries: int = 2):
        err: Optional[Exception] = None
        for n in range(tries):
            try:
                return fn(payload, sumber)
            except requests.HTTPError as e:
                err = e
                status = e.response.status_code if e.response is not None else 0
                if status in (401, 403, 404, 429):
                    self.trip_circuit_breaker(name, seconds=900, reason=f"HTTP {status}")
                    raise
                time.sleep(1.5 * (n + 1) + random.uniform(0.3, 0.9))
            except Exception as e:
                err = e
                if "CAPTCHA" in str(e).upper():
                    self.trip_circuit_breaker(name, seconds=900, reason="CAPTCHA")
                    raise
                time.sleep(1.5 * (n + 1) + random.uniform(0.3, 0.9))
        self.trip_circuit_breaker(name, seconds=600, reason=str(err))
        if err:
            raise err
        raise RuntimeError(f"Provider {name} gagal")

    def _cache_key(self, teks: str, target_lang: str) -> str:
        return teks if target_lang == "id" else f"[{target_lang}]::{teks}"

    def translate_one(self, teks: str, sumber: str = "auto", target_lang: Optional[str] = None) -> str:
        """Menerjemahkan satu baris teks dengan cache dan fallback berantai."""
        tgt = target_lang or self.target_lang
        key = self._cache_key(teks, tgt)
        with _CACHE_LOCK:
            if key in self.cache:
                return self.cache[key]

        provider_map: Dict[str, Callable[[str, str], str]] = {
            "bing_batch": self._p_bing,
            "bing": self._p_bing,
            "google_chrome": self._p_google_chrome,
            "google_gtx": self._p_google_gtx,
            "mymemory": self._p_mymemory,
        }

        for name in self._ordered_providers(batch_only=False):
            if not self.is_provider_active(name):
                continue
            fn = provider_map[name]
            try:
                hasil = self._call_with_retry(
                    name, lambda t, s, _fn=fn, _tgt=tgt: _fn(t, s, target_lang=_tgt), teks, sumber, tries=2
                )
                if hasil:
                    with _CACHE_LOCK:
                        self.cache[key] = hasil
                    time.sleep(random.uniform(0.25, 0.6))
                    return hasil
            except Exception as exc:
                self._log(f"    Provider {name} dilewati ({exc})")
                continue

        raise RuntimeError("Semua provider terjemahan gagal atau sedang dalam masa cooldown.")

    def translate_many(
        self,
        daftar: List[str],
        sumber: str = "auto",
        target_lang: Optional[str] = None,
        stop_check: Optional[Callable[[], bool]] = None,
        song_context: Optional[Dict[str, str]] = None,
    ) -> List[str]:
        """Menerjemahkan daftar baris secara efisien (batch terlebih dahulu lalu satuan)."""
        tgt = target_lang or self.target_lang
        if song_context:
            title = (song_context.get("title") or "").strip()
            artist = (song_context.get("artist") or "").strip()
            if title or artist:
                self._log(f"    [KONTEKS LAGU] {artist} — {title}" if artist and title else f"    [KONTEKS LAGU] {title or artist}")

        unik = list(dict.fromkeys(daftar))
        with _CACHE_LOCK:
            belum = [t for t in unik if self._cache_key(t, tgt) not in self.cache]

        if belum and (
            self.preferred_provider in ("auto", "bing_batch")
            and self.is_provider_active("bing_batch")
        ):
            try:
                hasil_batch = self._call_with_retry(
                    "bing_batch",
                    lambda b, s, _tgt=tgt: self._p_bing_batch(b, s, target_lang=_tgt),
                    belum,
                    sumber,
                    tries=2,
                )
                if len(hasil_batch) == len(belum):
                    for asli, terj in zip(belum, hasil_batch):
                        with _CACHE_LOCK:
                            self.cache[self._cache_key(asli, tgt)] = terj
                    self.save_cache()
            except Exception as e:
                self._log(f"    Mode batch dilewati ({e}), beralih ke mode satuan...")

        hasil_akhir: List[str] = []
        for t in daftar:
            if stop_check and stop_check():
                break
            terj = self.translate_one(t, sumber=sumber, target_lang=tgt)
            hasil_akhir.append(terj)

        self.save_cache()
        return hasil_akhir

    def translate_batch(
        self,
        daftar: List[str],
        source_lang: str = "auto",
        target_lang: Optional[str] = None,
        stop_check: Optional[Callable[[], bool]] = None,
        song_context: Optional[Dict[str, str]] = None,
    ) -> List[str]:
        """Alias grup batch; fallback satuan tetap memakai circuit breaker seluruh provider."""
        return self.translate_many(
            list(daftar),
            sumber=source_lang,
            target_lang=target_lang,
            stop_check=stop_check,
            song_context=song_context,
        )

    def update_entry(self, key: str, value: str) -> None:
        with _CACHE_LOCK:
            self.cache[key] = value
        self.save_cache()

    def delete_entry(self, key: str) -> None:
        with _CACHE_LOCK:
            if key in self.cache:
                del self.cache[key]
            self.save_cache()

    def clear_cache(self) -> None:
        with _CACHE_LOCK:
            self.cache.clear()
        self.save_cache()
