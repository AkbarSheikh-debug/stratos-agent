"""What the body process does first, before importing any capture or input library."""

from __future__ import annotations


def start_body() -> bool:
    """Make OS screen units equal physical pixels (Windows DPI awareness). Safe to repeat.

    Must run before mss, pynput or pywinauto are imported, or they may cache scaled
    coordinates. Returns True when the process is DPI aware (always True off Windows).
    """
    from stratos.vision.capture import ensure_dpi_aware  # imports no OS library

    return ensure_dpi_aware()
