"""Small latency statistics without numpy."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TypedDict


class Summary(TypedDict):
    p50: float | None
    p95: float | None
    min: float | None
    max: float | None
    n: int


def percentile(values: Iterable[float], p: float) -> float:
    """The p-th percentile (0..100) with linear interpolation between closest ranks.

    Same as numpy's default ("linear") method: rank = p/100 * (n - 1).
    """
    data = sorted(float(v) for v in values)
    if not data:
        raise ValueError("percentile of an empty sequence")
    if not 0.0 <= p <= 100.0:
        raise ValueError(f"percentile p must be in [0, 100], got {p}")
    rank = p / 100.0 * (len(data) - 1)
    lo = math.floor(rank)
    hi = min(lo + 1, len(data) - 1)
    return data[lo] + (data[hi] - data[lo]) * (rank - lo)


def summarize(values: Iterable[float]) -> Summary:
    data = [float(v) for v in values]
    if not data:
        return Summary(p50=None, p95=None, min=None, max=None, n=0)
    return Summary(
        p50=percentile(data, 50),
        p95=percentile(data, 95),
        min=min(data),
        max=max(data),
        n=len(data),
    )
