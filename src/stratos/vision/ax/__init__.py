"""stratos.vision.ax: accessibility backends. Importing this never imports an OS library."""

from __future__ import annotations

import sys

from stratos.vision.ax.base import AccessibilityBackend, NullAccessibility


def make_accessibility() -> AccessibilityBackend:
    """The backend for this platform, or a NullAccessibility saying why none works."""
    backend: AccessibilityBackend
    if sys.platform == "win32":
        from stratos.vision.ax.windows import WindowsAccessibility

        backend = WindowsAccessibility()
    elif sys.platform == "darwin":
        from stratos.vision.ax.macos import MacAccessibility

        backend = MacAccessibility()
    elif sys.platform.startswith("linux"):
        from stratos.vision.ax.linux import LinuxAccessibility

        backend = LinuxAccessibility()
    else:
        return NullAccessibility(f"no accessibility backend for {sys.platform}")
    if backend.available():
        return backend
    return NullAccessibility(f"{backend.name}: {backend.reason}")


__all__ = ["AccessibilityBackend", "NullAccessibility", "make_accessibility"]
