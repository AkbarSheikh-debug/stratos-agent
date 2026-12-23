"""`stratos demo eyes`: watch the change gate drop and send frames, then show the elements."""

from __future__ import annotations

import argparse
import io
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from stratos.vision.ax.base import AccessibilityBackend
from stratos.vision.capture import CapturedFrame, Capturer, encode_jpeg
from stratos.vision.coords import CoordinateMapper
from stratos.vision.elements import ElementTable
from stratos.vision.gate import ChangeGate

if TYPE_CHECKING:
    from PIL import Image

DEFAULT_OUT = Path("runs") / "eyes_last.jpg"
DEFAULT_FPS = 8.0
BAR_WIDTH = 30
BOX_COLOR = (255, 0, 160)


@dataclass
class EyesSummary:
    seen: int
    sent: int
    saved_to: Path | None
    table: ElementTable | None

    @property
    def dropped(self) -> int:
        return self.seen - self.sent

    @property
    def percent_saved(self) -> float:
        return 100.0 * self.dropped / self.seen if self.seen else 0.0


def diff_bar(diff: float, threshold: float, width: int = BAR_WIDTH) -> str:
    """ASCII bar, full at 4x the threshold, with "|" marking the threshold itself."""
    full = max(4 * threshold, 1.0)
    filled = min(width, round(width * diff / full))
    mark = min(width - 1, round(width * threshold / full))
    cells = ["#" if i < filled else "." for i in range(width)]
    if cells[mark] == ".":
        cells[mark] = "|"
    return "".join(cells)


def draw_elements(img: Image.Image, table: ElementTable) -> Image.Image:
    """A copy of ``img`` with each element's box and #id drawn on it (table in pixels)."""
    from PIL import ImageDraw

    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    for e in table.items:
        x, y, w, h = e.bbox
        draw.rectangle((x, y, x + w, y + h), outline=BOX_COLOR, width=2)
        label = f"#{e.id}"
        left, top, right, bottom = draw.textbbox((x + 2, y + 1), label)
        draw.rectangle((left - 1, top - 1, right + 1, bottom + 1), fill=BOX_COLOR)
        draw.text((x + 2, y + 1), label, fill=(255, 255, 255))
    return out


def run_eyes(
    capturer: Capturer,
    ax: AccessibilityBackend,
    gate: ChangeGate,
    *,
    seconds: float,
    fps: float = DEFAULT_FPS,
    target_app: str | None = None,
    out_path: Path = DEFAULT_OUT,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    write: Callable[[str], None] = print,
) -> EyesSummary:
    period = 1.0 / fps
    start = clock()
    seen = sent = 0
    last_sent: CapturedFrame | None = None
    while clock() - start < seconds:
        t0 = clock()
        frame = capturer.grab()
        send, diff = gate.check(frame.image, t0)
        seen += 1
        if send:
            sent += 1
            last_sent = frame
        verdict = "SENT" if send else "DROPPED"
        write(f"{seen:4d}  diff {diff:6.2f}  [{diff_bar(diff, gate.threshold)}]  {verdict}")
        sleep(max(0.0, period - (clock() - t0)))

    dropped = seen - sent
    pct = 100.0 * dropped / seen if seen else 0.0
    write("")
    write(f"frames seen {seen}, sent {sent}, dropped {dropped}, saved {pct:.1f}%")
    if last_sent is None:
        return EyesSummary(seen, sent, None, None)

    table = _annotate(last_sent, ax, target_app, sent, out_path, write)
    return EyesSummary(seen, sent, out_path, table)


def _annotate(
    frame: CapturedFrame,
    ax: AccessibilityBackend,
    target_app: str | None,
    seq: int,
    out_path: Path,
    write: Callable[[str], None],
) -> ElementTable:
    from PIL import Image as PILImage

    elements = ax.snapshot(target_app)
    texts = ax.texts(target_app)
    jpeg, shot_w, shot_h = encode_jpeg(frame.image)
    shot = PILImage.open(io.BytesIO(jpeg)).convert("RGB")
    mx, my, mw, mh = frame.monitor_rect
    mapper = CoordinateMapper(shot_w, shot_h, mw, mh, mx, my)
    table = ElementTable(elements, seq=seq, texts=texts).to_shot(mapper)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    draw_elements(shot, table).save(out_path, format="JPEG", quality=85)

    write(
        f"screen {mw}x{mh} OS units, screenshot {frame.image.width}x{frame.image.height} px, "
        f"scale {frame.scale:.2f}, sent as {shot_w}x{shot_h}"
    )
    write(f"accessibility: {ax.name}" + (f" ({ax.reason})" if ax.reason else ""))
    write(f"saved {out_path} with {len(table)} element box(es); {len(texts)} text node(s)")
    if len(table):
        write("")
        write(table.format())
    return table


def cmd_eyes(args: argparse.Namespace) -> int:
    from stratos.vision.ax import make_accessibility
    from stratos.vision.capture import MssCapturer

    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")  # element names can hold any Unicode
    gate = ChangeGate(threshold=args.threshold)
    ax = make_accessibility()
    try:
        with MssCapturer() as capturer:
            run_eyes(capturer, ax, gate, seconds=args.seconds, target_app=args.target_app)
    except KeyboardInterrupt:
        print("stopped")
        return 130
    except Exception as exc:  # noqa: BLE001 - no display or capture failure: say so plainly
        print(f"stratos demo eyes: screen capture failed: {exc}")
        return 1
    return 0
