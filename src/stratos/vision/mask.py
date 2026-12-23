"""Hide parts of a screenshot before it goes to a model. Both functions return new images."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

Rect = tuple[int, int, int, int]  # (x, y, w, h) in image pixels

MASK_FILL = (64, 64, 64)
MASK_TEXT = "[hidden]"
MASK_TEXT_COLOR = (200, 200, 200)


def _clip(rect: Rect, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Clip (x, y, w, h) to the image and return (left, top, right, bottom), or None if empty."""
    x, y, w, h = rect
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + w), min(height, y + h)
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def mask_rects(img: Image.Image, rects: Iterable[Rect]) -> Image.Image:
    """Fill each rect dark gray and write "[hidden]" in it. Pixels outside are untouched."""
    from PIL import Image as PILImage
    from PIL import ImageDraw

    out = img.convert("RGB").copy()
    for rect in rects:
        box = _clip(rect, out.width, out.height)
        if box is None:
            continue
        left, top, right, bottom = box
        # Draw on a patch the size of the rect, so the label can never spill outside it.
        patch = PILImage.new("RGB", (right - left, bottom - top), MASK_FILL)
        draw = ImageDraw.Draw(patch)
        tl, tt, tr, tb = draw.textbbox((0, 0), MASK_TEXT)
        tx = max(0, (patch.width - (tr - tl)) // 2)
        ty = max(0, (patch.height - (tb - tt)) // 2)
        draw.text((tx, ty), MASK_TEXT, fill=MASK_TEXT_COLOR)
        out.paste(patch, (left, top))
    return out


def keep_only(img: Image.Image, rect: Rect) -> Image.Image:
    """Black out everything outside ``rect``."""
    from PIL import Image as PILImage

    src = img.convert("RGB")
    out = PILImage.new("RGB", src.size, (0, 0, 0))
    box = _clip(rect, src.width, src.height)
    if box is not None:
        out.paste(src.crop(box), box[:2])
    return out
