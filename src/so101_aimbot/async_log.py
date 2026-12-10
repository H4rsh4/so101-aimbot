"""Background thread for console output and benchmark events.

Printing to a Windows console and appending benchmark rows can take
milliseconds; the perception and control loops hand that work off here so it
never delays a frame or a move.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from typing import Any

from so101_aimbot.eval.events import BenchEvent, BenchEventCallback, coerce_fields


class AsyncLogger:
    """Single consumer thread fed by a lock-free queue, started on first use."""

    def __init__(self, event_callback: BenchEventCallback | None = None) -> None:
        self.event_callback = event_callback
        self._queue: queue.SimpleQueue[tuple[Any, ...]] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()

    def log(self, message: str) -> None:
        self._put(("print", message))

    def event(self, kind: str, fields: dict[str, Any]) -> None:
        """Queue a bench event; the timestamp is taken on the caller's thread."""
        if self.event_callback is None:
            return
        self._put(("event", kind, time.perf_counter(), fields))

    def flush(self, timeout: float | None = None) -> None:
        """Block until everything queued so far has been handled."""
        if self._thread is None:
            return
        done = threading.Event()
        self._queue.put(("flush", done))
        done.wait(timeout)

    def _put(self, item: tuple[Any, ...]) -> None:
        if self._thread is None:
            with self._start_lock:
                if self._thread is None:
                    self._thread = threading.Thread(target=self._run, name="log", daemon=True)
                    self._thread.start()
        self._queue.put(item)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item[0] == "print":
                    print(item[1])
                elif item[0] == "event":
                    _, kind, stamp, fields = item
                    assert self.event_callback is not None
                    self.event_callback(
                        BenchEvent(kind=kind, monotonic_s=stamp, fields=coerce_fields(fields))
                    )
                elif item[0] == "flush":
                    item[1].set()
            except Exception:  # noqa: BLE001
                traceback.print_exc()
