"""
Manajemen backup aman (.tmp -> os.replace) dan pemulihan file asli
untuk koleksi lirik lagu (.LRC) maupun subtitle film (.SRT / .ASS).
"""

import os
import shutil
import tempfile
from datetime import datetime
from typing import Dict, List, Optional


def decode_text_bytes(raw: bytes) -> str:
    """Decode text safely while preserving BOM and Unicode control characters."""
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            return raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            raw = raw[len(b"\xef\xbb\xbf"):]
    for encoding in ("utf-8", "utf-16", "utf-16-le", "utf-16-be",
                     "gb18030", "shift_jis", "euc_kr", "cp1252"):
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return raw.decode("utf-8", errors="replace")


def encoding_for_raw(raw: bytes) -> str:
    return "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"


class BackupManager:
    """Mengelola pencadangan atomik dan pemulihan file ke struktur direktori relatif."""

    def __init__(self, backup_dirname: str = ".lrc_backup"):
        self.backup_dirname = backup_dirname

    def get_backup_root(self, base_folder: str) -> str:
        """Mengembalikan path direktori root cadangan di dalam folder koleksi."""
        return os.path.join(os.path.expanduser(base_folder), self.backup_dirname)

    def get_backup_path(self, target_file: str, base_folder: str) -> str:
        """Menghitung lokasi file cadangan dengan mempertahankan struktur subfolder album/film."""
        abs_target = os.path.abspath(os.path.expanduser(target_file))
        abs_base = os.path.abspath(os.path.expanduser(base_folder))
        backup_root = self.get_backup_root(abs_base)
        try:
            if os.path.commonpath([abs_target, abs_base]) == abs_base:
                rel_path = os.path.relpath(abs_target, abs_base)
            else:
                rel_path = os.path.basename(abs_target)
        except ValueError:
            rel_path = os.path.basename(abs_target)
        return os.path.join(backup_root, rel_path)

    def has_backup(self, target_file: str, base_folder: str) -> bool:
        """Memeriksa apakah file cadangan asli sudah tersedia."""
        return os.path.exists(self.get_backup_path(target_file, base_folder))

    def ensure_backup(self, target_file: str, base_folder: str) -> str:
        """
        Menyalin file asli ke folder backup HANYA jika belum ada cadangan sebelumnya,
        sehingga file asli pertama kali selalu terjaga murni.
        """
        backup_path = self.get_backup_path(target_file, base_folder)
        os.makedirs(os.path.dirname(backup_path), exist_ok=True)
        if not os.path.exists(backup_path) and os.path.isfile(target_file):
            fd, tmp_path = tempfile.mkstemp(
                dir=os.path.dirname(backup_path),
                prefix=f".{os.path.basename(backup_path)}.",
                suffix=".tmp",
            )
            os.close(fd)
            try:
                shutil.copy2(target_file, tmp_path)
                os.replace(tmp_path, backup_path)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
        return backup_path

    def atomic_write_lines(
        self,
        target_file: str,
        lines: List[str],
        encoding: str = "utf-8",
        base_folder: Optional[str] = None,
        create_backup: bool = True,
    ) -> None:
        """Menulis file secara aman via berkas sementara (.tmp) lalu os.replace."""
        if create_backup and base_folder:
            self.ensure_backup(target_file, base_folder)

        os.makedirs(os.path.dirname(os.path.abspath(target_file)), exist_ok=True)
        target_dir = os.path.dirname(os.path.abspath(target_file))
        fd, tmp_path = tempfile.mkstemp(
            dir=target_dir,
            prefix=f".{os.path.basename(target_file)}.",
            suffix=".tmp",
        )
        os.close(fd)
        try:
            with open(tmp_path, "w", encoding=encoding, newline="") as f:
                f.writelines(lines)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target_file)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def atomic_write_text(
        self,
        target_file: str,
        content: str,
        encoding: str = "utf-8",
        base_folder: Optional[str] = None,
        create_backup: bool = True,
    ) -> None:
        """Menulis string utuh ke file secara atomik (.tmp -> os.replace)."""
        if create_backup and base_folder:
            self.ensure_backup(target_file, base_folder)

        os.makedirs(os.path.dirname(os.path.abspath(target_file)), exist_ok=True)
        target_dir = os.path.dirname(os.path.abspath(target_file))
        fd, tmp_path = tempfile.mkstemp(
            dir=target_dir,
            prefix=f".{os.path.basename(target_file)}.",
            suffix=".tmp",
        )
        os.close(fd)
        try:
            with open(tmp_path, "w", encoding=encoding, newline="") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target_file)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def restore_file(self, target_file: str, base_folder: str) -> bool:
        """Memulihkan file asli dari folder cadangan ke lokasi semula."""
        backup_path = self.get_backup_path(target_file, base_folder)
        if not os.path.exists(backup_path):
            return False
        os.makedirs(os.path.dirname(os.path.abspath(target_file)), exist_ok=True)
        tmp_path = f"{target_file}.restore.tmp"
        shutil.copy2(backup_path, tmp_path)
        os.replace(tmp_path, target_file)
        return True

    def list_backups(self, base_folder: str) -> List[Dict[str, str]]:
        """Memindai semua file cadangan yang tersimpan di dalam folder backup."""
        abs_base = os.path.abspath(os.path.expanduser(base_folder))
        backup_root = self.get_backup_root(abs_base)
        results: List[Dict[str, str]] = []
        if not os.path.isdir(backup_root):
            return results

        for root, _, filenames in os.walk(backup_root):
            for fname in sorted(filenames):
                b_path = os.path.join(root, fname)
                rel_path = os.path.relpath(b_path, backup_root)
                orig_path = os.path.join(abs_base, rel_path)
                stat = os.stat(b_path)
                results.append(
                    {
                        "filename": fname,
                        "relative_path": rel_path,
                        "backup_path": b_path,
                        "original_path": orig_path,
                        "size_kb": f"{stat.st_size / 1024:.1f} KB",
                        "modified": datetime.fromtimestamp(stat.st_mtime).strftime(
                            "%Y-%m-%d %H:%M"
                        ),
                        "exists_in_library": "Ya" if os.path.exists(orig_path) else "Tidak",
                    }
                )
        return results

    def restore_all(self, base_folder: str) -> int:
        """Memulihkan seluruh file yang memiliki cadangan di base_folder."""
        restored = 0
        for item in self.list_backups(base_folder):
            if self.restore_file(item["original_path"], base_folder):
                restored += 1
        return restored
