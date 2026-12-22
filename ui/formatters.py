"""
Helper pemformatan teks, durasi ramah baca, label tombol proses dinamis,
dan cache disk snapshot Diff (maks. 20 file terbaru) agar RAM tetap hemat.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from typing import Dict, Optional, Tuple


def format_duration_human(seconds: float, lang: str = "id") -> str:
    """
    Memformat durasi detik menjadi string ramah baca:
    - ID: '1j 09m 53d', '2m 05d', '45d'
    - EN: '1h 09m 53s', '2m 05s', '45s'
    """
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)

    if lang == "en":
        if hours > 0:
            return f"{hours}h {minutes:02d}m {secs:02d}s"
        if minutes > 0:
            return f"{minutes}m {secs:02d}s"
        return f"{secs}s"

    # Default Indonesian
    if hours > 0:
        return f"{hours}j {minutes:02d}m {secs:02d}d"
    if minutes > 0:
        return f"{minutes}m {secs:02d}d"
    return f"{secs}d"


def format_start_process_label(selected_count: int, lang: str = "id") -> str:
    """Menghasilkan label tombol utama dinamis sesuai jumlah baris terpilih."""
    n = max(0, int(selected_count))
    if lang == "en":
        if n == 0:
            return "Start Process"
        if n == 1:
            return "Start Process (1 file)"
        return f"Start Process ({n} files)"
    if n == 0:
        return "Mulai Proses"
    return f"Mulai Proses ({n} file)"


class DiffDiskCache:
    """
    Menyimpan snapshot sebelum/sesudah tab Diff ke folder sementara di disk
    (maksimal `max_entries` file terbaru) supaya RAM tidak membengkak oleh
    isi teks penuh 100+ file saat batch berjalan.
    """

    def __init__(self, cache_dir: Optional[str] = None, max_entries: int = 20):
        self.max_entries = max(1, int(max_entries))
        if cache_dir:
            self.cache_dir = cache_dir
            os.makedirs(self.cache_dir, exist_ok=True)
        else:
            self.cache_dir = tempfile.mkdtemp(prefix="synclingo_diff_")

    def _entry_path(self, file_path: str) -> str:
        digest = hashlib.sha1(os.path.abspath(file_path).encode("utf-8", errors="ignore")).hexdigest()[:16]
        return os.path.join(self.cache_dir, f"{digest}.json")

    def store(self, file_path: str, before_text: str, after_text: str) -> None:
        """Menyimpan snapshot diff secara atomik dan memangkas entry terlama."""
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            target = self._entry_path(file_path)
            payload = {
                "path": os.path.abspath(file_path),
                "ts": time.time(),
                "before": before_text,
                "after": after_text,
            }
            tmp = target + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp, target)
            self._prune()
        except OSError:
            pass

    def load(self, file_path: str) -> Optional[Tuple[str, str]]:
        """Memuat snapshot diff secara lazy hanya ketika pengguna membuka baris."""
        target = self._entry_path(file_path)
        if not os.path.isfile(target):
            return None
        try:
            with open(target, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return str(data.get("before", "")), str(data.get("after", ""))
        except (OSError, ValueError, TypeError):
            pass
        return None

    def _prune(self) -> None:
        try:
            entries = []
            for name in os.listdir(self.cache_dir):
                if not name.endswith(".json"):
                    continue
                full = os.path.join(self.cache_dir, name)
                try:
                    entries.append((os.path.getmtime(full), full))
                except OSError:
                    continue
            if len(entries) > self.max_entries:
                entries.sort(key=lambda x: x[0])
                for _, old_path in entries[: len(entries) - self.max_entries]:
                    try:
                        os.remove(old_path)
                    except OSError:
                        pass
        except OSError:
            pass

    def clear(self) -> None:
        try:
            if not os.path.isdir(self.cache_dir):
                return
            for name in os.listdir(self.cache_dir):
                if name.endswith(".json") or name.endswith(".tmp"):
                    try:
                        os.remove(os.path.join(self.cache_dir, name))
                    except OSError:
                        pass
        except OSError:
            pass
