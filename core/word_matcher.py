"""
Pencocok kata (word matcher) mandiri untuk forced alignment LRC.
Dipisahkan dari core/gpu_aligner.py agar logika pencocokan mudah diuji secara unit
tanpa perlu memuat PyTorch, stable-ts, atau faster-whisper.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple


def match_line_words(
    kata_asli_list: List[str],
    kandidat_pool: List,
    start_ptr: int,
    *,
    lead_in_sec: float = 0.0,
    norm_fn: Callable[[str], str],
    lookahead: int = 3,
    consume_on_miss: bool = False,
) -> Tuple[List[Tuple[Optional[float], Optional[float], str]], int]:
    """
    Mencocokkan daftar kata asli satu baris lirik terhadap pool objek kata hasil alignment
    (.word, .start, .end) mulai dari index start_ptr.

    Jika consume_on_miss=False (mode linear lintas-baris seperti fallback all_words()),
    pointer tidak akan maju saat tidak ada kata yang cocok dalam jendela lookahead,
    sehingga sisa lagu tidak kehilangan timestamp akibat pergeseran pointer.
    """
    hasil_baris: List[Tuple[Optional[float], Optional[float], str]] = []
    ptr_cur = max(0, int(start_ptr))
    pool_len = len(kandidat_pool)
    lead_in = max(0.0, float(lead_in_sec))
    window = max(1, int(lookahead))

    for k_asli in kata_asli_list:
        target_norm = norm_fn(k_asli)
        kandidat = None
        for offset in range(window):
            if ptr_cur + offset < pool_len:
                w_obj = kandidat_pool[ptr_cur + offset]
                if not target_norm or norm_fn(w_obj.word) == target_norm:
                    kandidat = w_obj
                    ptr_cur = ptr_cur + offset + 1
                    break
        if kandidat is None and consume_on_miss and ptr_cur < pool_len:
            kandidat = kandidat_pool[ptr_cur]
            ptr_cur += 1

        if (
            kandidat is not None
            and kandidat.start is not None
            and not math.isnan(float(kandidat.start))
        ):
            t_w_start = max(0.0, float(kandidat.start) - lead_in)
            raw_end = getattr(kandidat, "end", None)
            if raw_end is None or math.isnan(float(raw_end)):
                t_w_end = t_w_start + 0.05
            else:
                t_w_end = max(t_w_start + 0.05, float(raw_end))
            hasil_baris.append((t_w_start, t_w_end, k_asli))
        else:
            hasil_baris.append((None, None, k_asli))

    return hasil_baris, ptr_cur
