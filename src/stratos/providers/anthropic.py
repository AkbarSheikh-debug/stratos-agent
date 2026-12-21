"""Anthropic Messages API streaming over raw HTTP."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from stratos.providers.base import ImageDetail, ProviderError, Reasoning, Usage, scrub
from stratos.providers.http import HttpProvider, Request
from stratos.providers.sse import sse_data

ANTHROPIC_VERSION = "2023-06-01"

# reasoning -> extra body fields. Claude thinks only when asked, so "low" sends nothing
# (a thinking budget would force temperature 1 and max_tokens above the budget).
# Check against current docs: docs.claude.com, extended thinking / effort.
REASONING: dict[str, dict[str, Any]] = {
    "off": {"thinking": {"type": "disabled"}},
    "low": {},
}

_ERROR_STATUS = {"overloaded_error": 529, "rate_limit_error": 429, "api_error": 500}


class AnthropicProvider(HttpProvider):
    def _build(
        self,
        system: str,
        prompt: str,
        images: Sequence[bytes],
        max_tokens: int,
        temperature: float,
        reasoning: Reasoning,
        image_detail: ImageDetail,
    ) -> Request:
        content: list[dict[str, Any]] = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": base64.b64encode(img).decode("ascii"),
                },
            }
            for img in images
        ]
        content.append({"type": "text", "text": prompt})
        body: dict[str, Any] = {
            "model": self.spec.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "messages": [{"role": "user", "content": content}],
        }
        if system:
            body["system"] = system
        if reasoning != "default":
            body.update(REASONING[reasoning])
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "anthropic-version": ANTHROPIC_VERSION,
            "x-api-key": self._key or "",
        }
        return f"{self.spec.base_url}/messages", headers, body

    async def _events(self, response: httpx.Response) -> AsyncIterator[str | Usage]:
        async for ev in sse_data(response):
            try:
                obj = json.loads(ev.data)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            kind = ev.event or obj.get("type")
            if kind == "error":
                err = obj.get("error") or {}
                etype = str(err.get("type", "error")) if isinstance(err, dict) else "error"
                msg = str(err.get("message", etype)) if isinstance(err, dict) else str(err)
                raise ProviderError(
                    scrub(f"stream error: {msg}", self._key)[:300], _ERROR_STATUS.get(etype)
                )
            if kind == "message_start":
                usage = (obj.get("message") or {}).get("usage") or {}
                yield Usage(usage.get("input_tokens"), usage.get("output_tokens"))
            elif kind == "content_block_delta":
                delta = obj.get("delta") or {}
                if delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
                    yield delta["text"]
            elif kind == "message_delta":
                usage = obj.get("usage") or {}
                yield Usage(usage.get("input_tokens"), usage.get("output_tokens"))
            elif kind == "message_stop":
                return
