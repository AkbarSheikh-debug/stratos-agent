"""FakeProvider: streams a fixed script in pieces, for tests and offline demos."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Literal

from stratos.providers.base import (
    ImageDetail,
    Provider,
    ProviderError,
    ProviderSpec,
    Reasoning,
    StreamMetrics,
)


@dataclass(frozen=True)
class FakeCall:
    system: str
    prompt: str
    images: int
    max_tokens: int
    temperature: float
    reasoning: Reasoning
    image_detail: ImageDetail


class FakeProvider(Provider):
    """Streams ``script`` cut into pieces of ``chunk_sizes`` (cycled) or random 1..8 sizes.

    ``ttft_ms`` is waited before the first piece, ``delay_ms`` between pieces.
    Every call is recorded in ``calls``.
    """

    def __init__(
        self,
        script: str = "ok",
        chunk_sizes: list[int] | Literal["random"] = "random",
        delay_ms: float = 0.0,
        ttft_ms: float = 0.0,
        seed: int = 0,
        model: str = "script",
    ) -> None:
        if isinstance(chunk_sizes, list) and (not chunk_sizes or min(chunk_sizes) < 1):
            raise ValueError("chunk_sizes must be positive integers")
        self.spec = ProviderSpec.parse(f"fake:{model}")
        self.script = script
        self.chunk_sizes = chunk_sizes
        self.delay_ms = delay_ms
        self.ttft_ms = ttft_ms
        self._rng = random.Random(seed)
        self.calls: list[FakeCall] = []
        self.last_metrics = StreamMetrics()

    def pieces(self) -> list[str]:
        out: list[str] = []
        i = 0
        n = 0
        while i < len(self.script):
            if self.chunk_sizes == "random":
                size = self._rng.randint(1, 8)
            else:
                size = self.chunk_sizes[n % len(self.chunk_sizes)]
            out.append(self.script[i : i + size])
            i += size
            n += 1
        return out

    async def stream_text(
        self,
        system: str,
        prompt: str,
        images: Sequence[bytes] = (),
        max_tokens: int = 512,
        temperature: float = 0.0,
        reasoning: Reasoning = "default",
        image_detail: ImageDetail = "auto",
    ) -> AsyncIterator[str]:
        self.calls.append(
            FakeCall(system, prompt, len(images), max_tokens, temperature, reasoning, image_detail)
        )
        metrics = StreamMetrics(request_start=time.time())
        self.last_metrics = metrics
        t0 = time.perf_counter()
        try:
            if self.ttft_ms > 0:
                await asyncio.sleep(self.ttft_ms / 1000.0)
            for index, piece in enumerate(self.pieces()):
                if index and self.delay_ms > 0:
                    await asyncio.sleep(self.delay_ms / 1000.0)
                if metrics.ttft_ms is None:
                    metrics.ttft_ms = (time.perf_counter() - t0) * 1000.0
                metrics.chunks += 1
                metrics.chars += len(piece)
                yield piece
            if metrics.chars == 0:
                raise ProviderError("empty reply")
        finally:
            metrics.total_ms = (time.perf_counter() - t0) * 1000.0
