"""Shared console, with the Windows encoding problem solved once.

Ratings print as `4.28★` and separators as `—`. On a stock Windows console
stdout is cp1252, and rich raises UnicodeEncodeError on the first star rather
than degrading — so a working query looks like a crash.

Two steps, both no-ops elsewhere: ask the console for UTF-8, then reconfigure
the streams with errors="replace" so an old terminal that ignores step 1 prints
a placeholder instead of blowing up mid-table.
"""

from __future__ import annotations

import sys

from rich.console import Console


def _enable_utf8() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        except Exception:  # noqa: BLE001 — not a console (piped, redirected, CI)
            pass

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


_enable_utf8()

console = Console()
