"""Newline-delimited JSON over an httpx streaming response (used by Ollama)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from stratos.providers.base import ProviderError
from stratos.providers.sse import iter_lines


async def ndjson_objects(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    """Yield one JSON object per non-blank line."""
    async for line in iter_lines(response):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            raise ProviderError("malformed NDJSON line in stream") from None
        if isinstance(obj, dict):
            yield obj
