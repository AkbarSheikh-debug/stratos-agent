"""Gemini streamGenerateContent over SSE."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from stratos.providers.base import ImageDetail, Reasoning, Usage
from stratos.providers.http import HttpProvider, Request, raise_stream_error
from stratos.providers.sse import sse_data

# reasoning -> generationConfig fields. Budget 0 turns thinking off on Flash models;
# some Pro models cannot go below a minimum budget and will reject 0.
# Check against current docs: ai.google.dev/gemini-api/docs/thinking.
REASONING: dict[str, dict[str, Any]] = {
    "off": {"thinkingConfig": {"thinkingBudget": 0}},
    "low": {"thinkingConfig": {"thinkingBudget": 512}},
}


class GeminiProvider(HttpProvider):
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
        parts: list[dict[str, Any]] = [{"text": prompt}]
        for img in images:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(img).decode("ascii"),
                    }
                }
            )
        config: dict[str, Any] = {"maxOutputTokens": max_tokens, "temperature": temperature}
        if reasoning != "default":
            config.update(REASONING[reasoning])
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": config,
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        model = self.spec.model.removeprefix("models/")
        url = f"{self.spec.base_url}/models/{model}:streamGenerateContent?alt=sse"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._key or ""}
        return url, headers, body

    async def _events(self, response: httpx.Response) -> AsyncIterator[str | Usage]:
        async for ev in sse_data(response):
            try:
                obj = json.loads(ev.data)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            raise_stream_error(obj, self._key)
            candidates = obj.get("candidates") or []
            if candidates and isinstance(candidates[0], dict):
                for part in (candidates[0].get("content") or {}).get("parts") or []:
                    if part.get("thought"):
                        continue  # thinking summaries are not reply text
                    text = part.get("text")
                    if isinstance(text, str) and text:
                        yield text
            meta = obj.get("usageMetadata")
            if isinstance(meta, dict):
                completion = meta.get("candidatesTokenCount")
                thoughts = meta.get("thoughtsTokenCount")
                if completion is not None or thoughts is not None:
                    completion = (completion or 0) + (thoughts or 0)  # thinking is billed too
                yield Usage(meta.get("promptTokenCount"), completion)
