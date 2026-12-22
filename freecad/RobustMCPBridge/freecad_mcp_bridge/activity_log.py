"""Record what the bridge does, and where FreeCAD is stuck when it freezes.

The log is one local text file in FreeCAD's user data folder. It holds the names
and duration of BIM operations and permission requests, never their contents.

``alive`` must be called regularly from FreeCAD's main thread. If the calls stop
for ``FREEZE_SECONDS``, the window has stopped responding, and ``faulthandler``
writes what each Python thread is doing. Its timer runs outside Python, so this
works even while the interpreter is blocked.
"""

from __future__ import annotations

import faulthandler
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import TextIO

FILE_NAME = "robust-mcp-bridge-activity.log"
FREEZE_SECONDS = 20
MAX_BYTES = 1_000_000


class ActivityLog:
    """An append-only log that never raises: logging must not break a tool."""

    def __init__(self) -> None:
        self._file: TextIO | None = None
        self._lock = threading.Lock()
        self._last_alive = 0.0

    @property
    def path(self) -> str | None:
        """The log file, or None when logging is off."""
        return self._file.name if self._file else None

    def open(self, folder: str | Path) -> None:
        """Start logging in a folder; keep one older file when it gets long."""
        self.close()
        with suppress(OSError):
            path = Path(folder) / FILE_NAME
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > MAX_BYTES:
                path.replace(path.with_suffix(".old.log"))
            self._file = path.open("a", encoding="utf-8", buffering=1)
            self.note("bridge started")

    def note(self, text: str) -> None:
        """Write one line with the local time."""
        with self._lock, suppress(OSError, ValueError):
            if self._file is not None:
                stamp = time.strftime("%Y-%m-%d %H:%M:%S")
                self._file.write(f"{stamp} {' '.join(text.split())}\n")

    def alive(self) -> None:
        """Tell the log that FreeCAD's main thread is still running."""
        if self._file is None:
            return
        now = time.monotonic()
        if self._last_alive and now - self._last_alive > FREEZE_SECONDS:
            self.note(
                f"FreeCAD responds again after {now - self._last_alive:.0f} seconds"
            )
        self._last_alive = now
        with suppress(Exception):
            faulthandler.dump_traceback_later(FREEZE_SECONDS, file=self._file)

    def close(self) -> None:
        """Stop watching and close the file."""
        if self._file is None:
            return
        with suppress(Exception):
            faulthandler.cancel_dump_traceback_later()
        self.note("bridge stopped")
        with suppress(OSError):
            self._file.close()
        self._file = None
        self._last_alive = 0.0


activity = ActivityLog()


def describe_error(error: BaseException) -> str:
    """The kind of error only: messages can contain names and paths."""
    return type(error).__name__


__all__ = ["ActivityLog", "activity", "describe_error"]
