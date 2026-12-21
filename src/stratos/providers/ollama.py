"""Ollama native /api/chat streaming (NDJSON). Local and free: never budget-capped."""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from stratos.providers.base import ImageDetail, ProviderError, Reasoning, Usage
from stratos.providers.http import HttpProvider, Request, raise_stream_error
from stratos.providers.ndjson import ndjson_objects

KEEP_ALIVE = "10m"

# reasoning -> top-level fields. "think" takes a bool, or a level for models that support one.
# Check against current docs: docs.ollama.com/capabilities/thinking.
REASONING: dict[str, dict[str, Any]] = {
    "off": {"think": False},
    "low": {"think": "low"},
}


class OllamaProvider(HttpProvider):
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
        user: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user["images"] = [base64.b64encode(img).decode("ascii") for img in images]
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append(user)
        body: dict[str, Any] = {
            "model": self.spec.model,
            "messages": messages,
            "stream": True,
            "keep_alive": KEEP_ALIVE,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if reasoning != "default":
            body.update(REASONING[reasoning])
        return f"{self.spec.base_url}/api/chat", {"Content-Type": "application/json"}, body

    async def _events(self, response: httpx.Response) -> AsyncIterator[str | Usage]:
        async for obj in ndjson_objects(response):
            raise_stream_error(obj, None)
            message = obj.get("message") or {}
            text = message.get("content")  # message.thinking is never returned
            if isinstance(text, str) and text:
                yield text
            if obj.get("done"):
                yield Usage(obj.get("prompt_eval_count"), obj.get("eval_count"))
                return

    async def warm(self) -> None:
        """Load the model with a 1-token request so the first real call is fast."""
        body = {
            "model": self.spec.model,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "keep_alive": KEEP_ALIVE,
            "options": {"num_predict": 1},
        }
        try:
            resp = await self.client.post(f"{self.spec.base_url}/api/chat", json=body)
        except httpx.HTTPError as exc:
            raise ProviderError(f"ollama warm-up failed: {type(exc).__name__}") from None
        if resp.status_code >= 400:
            raise ProviderError("ollama warm-up failed", status=resp.status_code)
