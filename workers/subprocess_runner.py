"""
Runner proses anak terisolasi (`spawn`) untuk setiap grup model GPU.
Memastikan begitu satu grup model (`small` / `large-v3-turbo`) selesai atau
dihentikan aman, kernel OS langsung mengembalikan 100% arena memori
`ctranslate2`, `torch`, `numpy`, dan `glibc` (target RAM < 400 MB).
"""

from __future__ import annotations

import multiprocessing as mp
import queue
from typing import Callable, Dict, List, Optional


def _default_group_entry(
    task_fn: Callable,
    payload: Dict[str, object],
    event_q: "mp.Queue",
) -> None:
    try:
        result = task_fn(payload, event_q)
        event_q.put({"type": "done", "result": result})
    except Exception as exc:
        event_q.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})


def run_in_spawn_subprocess(
    task_fn: Callable,
    payload: Dict[str, object],
    on_event: Optional[Callable[[Dict[str, object]], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
    poll_interval: float = 0.15,
    terminate_timeout: float = 3.0,
) -> Dict[str, object]:
    """
    Menjalankan `task_fn(payload, event_q)` dalam child process `spawn` terpisah.
    Mengembalikan dict hasil akhir (`{"type": "done"|"stopped"|"error", ...}`).
    """
    ctx = mp.get_context("spawn")
    event_q: "mp.Queue" = ctx.Queue()
    proc = ctx.Process(target=_default_group_entry, args=(task_fn, payload, event_q), daemon=True)
    proc.start()

    final_msg: Dict[str, object] = {"type": "error", "message": "Subprocess exited without result"}
    stopped = False

    try:
        while True:
            if stop_check is not None and stop_check() and not stopped:
                stopped = True
                if proc.is_alive():
                    proc.terminate()
                final_msg = {"type": "stopped", "message": "Dihentikan aman oleh pengguna"}
                break

            try:
                msg = event_q.get(timeout=poll_interval)
                if isinstance(msg, dict):
                    mtype = msg.get("type")
                    if mtype in ("done", "error"):
                        final_msg = msg
                        break
                    if on_event is not None:
                        on_event(msg)
            except queue.Empty:
                if not proc.is_alive():
                    # Kuras sisa pesan jika ada
                    while True:
                        try:
                            msg = event_q.get_nowait()
                            if isinstance(msg, dict):
                                if msg.get("type") in ("done", "error"):
                                    final_msg = msg
                                elif on_event is not None:
                                    on_event(msg)
                        except queue.Empty:
                            break
                    break
    finally:
        if proc.is_alive():
            proc.join(timeout=terminate_timeout)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1.0)
        else:
            proc.join(timeout=0.5)
        try:
            event_q.close()
            event_q.join_thread()
        except Exception:
            pass

    return final_msg
