"""ChangeGate: decide whether a new screenshot differs enough to be worth sending.

The gate shrinks each frame to a small gray thumbnail and takes the mean absolute
difference (0..255) against the thumbnail of the last frame it SENT. Comparing with the
last sent frame, not the last seen one, means slow drift (a progress bar creeping, text
appearing letter by letter) adds up and eventually crosses the threshold, instead of
every tiny step being dropped forever.

The protocol's ``frame.diff`` is 0..1; divide ``diff`` by 255 when filling it in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from PIL import Image

FIRST_FRAME_DIFF = 255.0


class ChangeGate:
    """Send a frame when it changed by at least ``threshold``, or ``keyframe_s`` passed."""

    def __init__(
        self,
        threshold: float = 2.5,
        keyframe_s: float = 5.0,
        thumb: tuple[int, int] = (64, 36),
    ) -> None:
        if threshold < 0:
            raise ValueError("threshold must be >= 0")
        if keyframe_s <= 0:
            raise ValueError("keyframe_s must be > 0")
        if thumb[0] <= 0 or thumb[1] <= 0:
            raise ValueError("thumb size must be positive")
        self.threshold = threshold
        self.keyframe_s = keyframe_s
        self.thumb = thumb
        self._last_sent: np.ndarray | None = None
        self._last_sent_at: float = 0.0

    def _thumbnail(self, img: Image.Image) -> np.ndarray:
        from PIL import Image as PILImage  # lazy, keeps import of this module cheap

        small = img.convert("L").resize(self.thumb, PILImage.Resampling.BILINEAR)
        return np.asarray(small, dtype=np.float32)

    def check(self, img: Image.Image, now: float) -> tuple[bool, float]:
        """Return ``(send, diff)``. ``now`` is a monotonic time in seconds."""
        thumb = self._thumbnail(img)
        if self._last_sent is None:
            self._remember(thumb, now)
            return True, FIRST_FRAME_DIFF
        diff = float(np.mean(np.abs(thumb - self._last_sent)))
        keyframe_due = (now - self._last_sent_at) >= self.keyframe_s
        if diff >= self.threshold or keyframe_due:
            self._remember(thumb, now)
            return True, diff
        return False, diff

    def reset(self) -> None:
        """Forget the last sent frame, so the next one always sends."""
        self._last_sent = None
        self._last_sent_at = 0.0

    def _remember(self, thumb: np.ndarray, now: float) -> None:
        self._last_sent = thumb
        self._last_sent_at = now
