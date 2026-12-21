"""Server-sent events over an httpx streaming response.

Bytes are decoded with an incremental UTF-8 decoder, so a character split across two
network packets decodes correctly, and lines may be cut at any byte.
"""

from __future__ import annotations

import codecs
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx


async def iter_lines(response: httpx.Response) -> AsyncIterator[str]:
    """Yield text lines without their line ending (\\n or \\r\\n)."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buffer = ""
    async for chunk in response.aiter_bytes():
        buffer += decoder.decode(chunk)
        while True:
            cut = buffer.find("\n")
            if cut < 0:
                break
            line, buffer = buffer[:cut], buffer[cut + 1 :]
            yield line.removesuffix("\r")
    buffer += decoder.decode(b"", final=True)
    if buffer:
        yield buffer.removesuffix("\r")


@dataclass(frozen=True)
class SSEEvent:
    event: str | None  # the "event:" name, None when the server sent none
    data: str


async def sse_data(response: httpx.Response) -> AsyncIterator[SSEEvent]:
    """Yield one SSEEvent per event. A blank line ends an event.

    Comment lines (starting with ":") and id:/retry: lines are ignored.
    """
    data: list[str] = []
    event: str | None = None
    async for line in iter_lines(response):
        if not line:
            if data:
                yield SSEEvent(event, "\n".join(data))
            data, event = [], None
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if name == "data":
            data.append(value)
        elif name == "event":
            event = value
        # "id", "retry" and unknown fields are ignored
    if data:  # stream ended without the final blank line
        yield SSEEvent(event, "\n".join(data))
