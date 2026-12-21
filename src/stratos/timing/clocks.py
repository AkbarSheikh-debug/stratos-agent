"""Per-action timing: six clocks measured with perf_counter, logged as JSONL under runs/."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

# Each clock is the time between its "<stem>_start" and "<stem>_end" marks.
CLOCK_NAMES: tuple[str, ...] = (
    "observation_ms",
    "transport_ms",
    "inference_ms",
    "dispatch_ms",
    "app_response_ms",
    "feedback_ms",
)
_STEMS = {name: name.removesuffix("_ms") for name in CLOCK_NAMES}
MARK_NAMES: frozenset[str] = frozenset(
    f"{stem}_{edge}" for stem in _STEMS.values() for edge in ("start", "end")
)


class ActionTimer:
    """Collects marks for one action and turns them into the six clocks.

    ``mark("inference_start")`` ... ``mark("inference_end")`` gives ``inference_ms``.
    A clock measured elsewhere (for example by the body, or from wall-clock timestamps
    across processes) is stored with ``set()`` and wins over marks.
    """

    def __init__(
        self,
        action_id: str,
        line: str = "",
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.action_id = action_id
        self.line = line
        self.ts = time.time_ns() // 1_000_000
        self._clock = clock
        self._marks: dict[str, float] = {}
        self._set: dict[str, float] = {}

    def mark(self, name: str) -> float:
        if name not in MARK_NAMES:
            raise ValueError(f"unknown timing mark {name!r}")
        value = self._clock()
        self._marks[name] = value
        return value

    def set(self, clock_name: str, ms: float) -> None:
        if clock_name not in _STEMS:
            raise ValueError(f"unknown clock {clock_name!r}")
        self._set[clock_name] = float(ms)

    def clock_ms(self, clock_name: str) -> float | None:
        if clock_name in self._set:
            return self._set[clock_name]
        stem = _STEMS[clock_name]
        start = self._marks.get(f"{stem}_start")
        end = self._marks.get(f"{stem}_end")
        if start is None or end is None:
            return None
        return round((end - start) * 1000.0, 3)

    def to_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {"ts": self.ts, "action_id": self.action_id, "line": self.line}
        for name in CLOCK_NAMES:
            record[name] = self.clock_ms(name)
        return record


class RunLog:
    """Appends one JSON object per line to runs/<YYYYmmdd-HHMMSS>.jsonl."""

    def __init__(self, directory: Path | str = "runs", started: datetime | None = None) -> None:
        stamp = (started or datetime.now()).strftime("%Y%m%d-%H%M%S")
        self.path = Path(directory) / f"{stamp}.jsonl"

    def write(self, record: Mapping[str, Any]) -> None:
        # allow_nan=False: a NaN timing would make the line invalid JSON.
        line = json.dumps(dict(record), ensure_ascii=False, allow_nan=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
