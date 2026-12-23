"""Screen capture, JPEG encoding and DPI awareness.

Units, spelled out because mixing them up is a classic bug:

* A screenshot is in PHYSICAL PIXELS.
* The mouse and the accessibility tree speak OS SCREEN UNITS.

The two differ on Retina Macs (points; the screenshot is 2x bigger) and on Windows
displays scaled above 100% unless the process is DPI aware. ``ensure_dpi_aware()``
makes a Windows process per-monitor DPI aware, so mss, UI Automation and pynput all
report physical pixels and ``scale`` is 1.0. The body calls it first thing at start-up,
before importing any capture or input library. macOS needs no call: events and
accessibility use points, and ``CapturedFrame.scale`` is 2.0 on Retina.

Everywhere, ``screen_w`` and ``screen_h`` in a CoordinateMapper are OS screen units,
never screenshot pixels. ``CapturedFrame.monitor_rect`` is in OS screen units too.
"""

from __future__ import annotations

import io
import itertools
import logging
import sys
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

from stratos.protocol.envelope import now_ms

if TYPE_CHECKING:
    from PIL import Image

log = logging.getLogger(__name__)

Rect = tuple[int, int, int, int]  # (x, y, w, h)

# Windows: DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 is the pseudo-handle -4.
_DPI_CONTEXT_PER_MONITOR_V2 = -4
# shcore PROCESS_DPI_AWARENESS: PROCESS_PER_MONITOR_DPI_AWARE.
_PROCESS_PER_MONITOR_DPI_AWARE = 2
_E_ACCESSDENIED = -2147024891  # 0x80070005: awareness was already set, which is fine

_dpi_result: bool | None = None  # None until the first ensure_dpi_aware() call


@dataclass(frozen=True)
class CapturedFrame:
    """One screenshot. ``monitor_rect`` is (x, y, w, h) in OS screen units."""

    image: Image.Image
    monitor_rect: Rect
    captured_ts: int  # wall-clock ms

    @property
    def scale(self) -> float:
        """Screenshot pixels per OS screen unit: 1.0 normally, 2.0 on a Retina Mac."""
        return self.image.width / self.monitor_rect[2]


class Capturer(ABC):
    """Grabs one monitor as a PIL image."""

    @abstractmethod
    def grab(self) -> CapturedFrame: ...

    def close(self) -> None:
        """Release OS resources (optional; the default does nothing)."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class MssCapturer(Capturer):
    """Captures a monitor with mss (imported lazily). ``monitor=1`` is the primary one."""

    def __init__(self, monitor: int = 1) -> None:
        self.monitor = monitor
        self._sct: Any = None

    def _open(self) -> Any:
        if self._sct is None:
            import mss  # lazy: importing stratos must not need a display

            factory = getattr(mss, "MSS", None) or mss.mss  # mss>=10 renamed the class
            self._sct = factory()
        return self._sct

    def grab(self) -> CapturedFrame:
        from PIL import Image as PILImage

        sct = self._open()
        monitors = sct.monitors
        if self.monitor >= len(monitors):
            raise RuntimeError(f"monitor {self.monitor} not found ({len(monitors) - 1} present)")
        mon = monitors[self.monitor]
        shot = sct.grab(mon)
        image = PILImage.frombytes("RGB", shot.size, shot.rgb)
        rect = (int(mon["left"]), int(mon["top"]), int(mon["width"]), int(mon["height"]))
        return CapturedFrame(image=image, monitor_rect=rect, captured_ts=now_ms())

    def close(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None


class FakeCapturer(Capturer):
    """Cycles through the given frames. ``monitor_rect`` defaults to the image size."""

    def __init__(self, frames: Sequence[Image.Image], monitor_rect: Rect | None = None) -> None:
        if not frames:
            raise ValueError("FakeCapturer needs at least one frame")
        self.frames = list(frames)
        first = self.frames[0]
        self.monitor_rect: Rect = monitor_rect or (0, 0, first.width, first.height)
        self._cycle = itertools.cycle(self.frames)
        self.grabs = 0

    def grab(self) -> CapturedFrame:
        self.grabs += 1
        return CapturedFrame(
            image=next(self._cycle), monitor_rect=self.monitor_rect, captured_ts=now_ms()
        )


def resized_size(width: int, height: int, max_width: int) -> tuple[int, int]:
    """The size after shrinking to ``max_width`` keeping aspect ratio (never enlarges)."""
    if width <= max_width:
        return width, height
    return max_width, max(1, round(height * max_width / width))


def encode_jpeg(
    img: Image.Image, max_width: int = 1280, quality: int = 75
) -> tuple[bytes, int, int]:
    """Shrink to at most ``max_width`` (keeping aspect ratio) and encode as JPEG."""
    from PIL import Image as PILImage

    w, h = resized_size(img.width, img.height, max_width)
    out = img.convert("RGB")
    if (w, h) != (img.width, img.height):
        out = out.resize((w, h), PILImage.Resampling.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), w, h


def _is_windows() -> bool:
    return sys.platform == "win32"


def _apply_windows_dpi_awareness() -> bool:
    """Make this process per-monitor DPI aware (v2), falling back to shcore. True on success."""
    import ctypes

    windll: Any = getattr(ctypes, "windll")  # noqa: B009 - only exists on Windows
    try:
        user32 = windll.user32
        user32.SetProcessDpiAwarenessContext.restype = ctypes.c_bool
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(_DPI_CONTEXT_PER_MONITOR_V2)):
            return True
    except (AttributeError, OSError):
        pass  # Windows older than 10 1703: no awareness contexts
    try:
        hr = int(windll.shcore.SetProcessDpiAwareness(_PROCESS_PER_MONITOR_DPI_AWARE))
    except (AttributeError, OSError):
        log.warning("could not make the process DPI aware; coordinates may be scaled")
        return False
    # E_ACCESSDENIED means awareness was already set (by us or the manifest), which is fine.
    return hr in (0, _E_ACCESSDENIED)


def ensure_dpi_aware() -> bool:
    """Make OS screen units equal physical pixels on Windows. Safe to call more than once.

    Returns True when the process is DPI aware (or on macOS and Linux, where nothing is
    needed). Call it before importing mss, pynput or pywinauto.
    """
    global _dpi_result
    if _dpi_result is not None:
        return _dpi_result
    _dpi_result = _apply_windows_dpi_awareness() if _is_windows() else True
    return _dpi_result


@dataclass(frozen=True)
class ScreenInfo:
    screen_w: int  # OS screen units
    screen_h: int
    shot_w: int  # screenshot pixels
    shot_h: int

    @property
    def scale(self) -> float:
        return self.shot_w / self.screen_w


def describe_screen(capturer: Capturer | None = None) -> ScreenInfo | None:
    """Grab one frame and report its size in OS units and pixels, or None with no display."""
    try:
        cap = capturer or MssCapturer()
        try:
            frame = cap.grab()
        finally:
            if capturer is None:
                cap.close()
    except Exception as exc:  # noqa: BLE001 - no lib, no display or a driver error: no screen
        log.info("no screen: %s", exc)
        return None
    _, _, w, h = frame.monitor_rect
    return ScreenInfo(screen_w=w, screen_h=h, shot_w=frame.image.width, shot_h=frame.image.height)
