"""Tools to find where system RAM is used (debugging only).

Turned on with `tune.py --debug-memory`, which sets the MEM_DEBUG environment
variable so `models.py` adds its own per-batch logging too.

- `log_memory(where)`: one line with process / system RAM (and GPU memory).
- `start_watcher()`: background thread that prints the main thread's Python
  stack whenever this process's RAM grows quickly, so the line responsible is
  visible even if the process is killed for running out of RAM right after.
"""

import os
import resource
import sys
import threading
import time
import traceback

import psutil
import torch

GB = 1024**3


def enabled() -> bool:
    return os.environ.get("MEM_DEBUG") == "1"


def rss_gb() -> float:
    return psutil.Process().memory_info().rss / GB


def log_memory(where: str) -> None:
    """Print this process's RAM now and at its peak, plus free system RAM (and GPU)."""
    # ru_maxrss is in KB on Linux, bytes on macOS
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = peak / GB if sys.platform == "darwin" else peak / 1024**2
    vm = psutil.virtual_memory()
    msg = (
        f"[mem] {where:<22} process {rss_gb():5.1f} GB (peak {peak:5.1f}) | "
        f"system available {vm.available / GB:5.1f} / {vm.total / GB:.1f} GB"
    )
    if torch.cuda.is_available():
        msg += (
            f" | GPU allocated {torch.cuda.memory_allocated() / GB:5.1f} GB"
            f" (reserved {torch.cuda.memory_reserved() / GB:.1f})"
        )
    print(msg, flush=True)


def start_watcher(step_gb: float = 0.5, interval: float = 0.2) -> None:
    """Print the main thread's stack each time RAM grows by `step_gb` since the last report."""
    main_id = threading.main_thread().ident
    assert main_id is not None

    def watch() -> None:
        last = rss_gb()
        while True:
            time.sleep(interval)
            now = rss_gb()
            if now - last >= step_gb:
                frame = sys._current_frames().get(main_id)
                stack = "".join(traceback.format_stack(frame)[-15:]) if frame else "?"
                print(
                    f"\n[memwatch] RAM {last:.1f} -> {now:.1f} GB "
                    f"(system available {psutil.virtual_memory().available / GB:.1f} GB); "
                    f"main thread is at:\n{stack}",
                    file=sys.stderr,
                    flush=True,
                )
                last = now
            elif now < last:
                last = now  # follow drops, so the next rise is reported again

    threading.Thread(target=watch, daemon=True, name="memwatch").start()
    print(f"[memwatch] watching RAM (reports every +{step_gb} GB)", flush=True)
