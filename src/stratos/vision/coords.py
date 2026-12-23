"""CoordinateMapper: convert between model output, screenshot pixels and OS screen units.

* "pixels": a point in the (possibly downscaled) screenshot the model saw.
* "norm1000": 0..1000 on both axes of that screenshot.
* OS screen units: what the mouse and the accessibility tree use. ``screen_w`` and
  ``screen_h`` are ALWAYS in these units, never screenshot pixels (see capture.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CoordSpace = Literal["pixels", "norm1000"]
NORM = 1000


def _clamp(value: float, low: int, high: int) -> int:
    return max(low, min(high, round(value)))


@dataclass(frozen=True)
class CoordinateMapper:
    shot_w: int
    shot_h: int
    screen_w: int  # OS screen units
    screen_h: int  # OS screen units
    origin_x: int = 0  # monitor's top-left in OS screen units (non-zero on a second monitor)
    origin_y: int = 0

    def __post_init__(self) -> None:
        if min(self.shot_w, self.shot_h, self.screen_w, self.screen_h) <= 0:
            raise ValueError("CoordinateMapper sizes must be positive")

    def model_to_shot(self, x: float, y: float, space: CoordSpace) -> tuple[int, int]:
        """A point from the model, in ``space``, to screenshot pixels inside the image."""
        if space == "norm1000":
            x, y = x * self.shot_w / NORM, y * self.shot_h / NORM
        elif space != "pixels":
            raise ValueError(f"unknown coordinate space {space!r}")
        return _clamp(x, 0, self.shot_w - 1), _clamp(y, 0, self.shot_h - 1)

    def shot_to_screen(self, x: float, y: float) -> tuple[int, int]:
        """Screenshot pixels to OS screen units, clamped inside the monitor."""
        sx = self.origin_x + x * self.screen_w / self.shot_w
        sy = self.origin_y + y * self.screen_h / self.shot_h
        return (
            _clamp(sx, self.origin_x, self.origin_x + self.screen_w - 1),
            _clamp(sy, self.origin_y, self.origin_y + self.screen_h - 1),
        )

    def screen_to_shot(self, x: float, y: float) -> tuple[int, int]:
        """OS screen units to screenshot pixels, clamped inside the image."""
        px = (x - self.origin_x) * self.shot_w / self.screen_w
        py = (y - self.origin_y) * self.shot_h / self.screen_h
        return _clamp(px, 0, self.shot_w - 1), _clamp(py, 0, self.shot_h - 1)
