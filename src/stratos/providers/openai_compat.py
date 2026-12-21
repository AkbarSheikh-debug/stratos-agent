"""OpenAI-style /chat/completions streaming: openai, openrouter, deepseek, lmstudio, vllm,
openai-compatible."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from stratos.providers.base import ImageDetail, ProviderError, Reasoning, Usage
from stratos.providers.http import HttpProvider, Request, raise_stream_error
from stratos.providers.sse import sse_data

# reasoning -> extra body fields, per vendor. Vendors not listed get nothing extra.
# Check against current docs: platform.openai.com/docs (reasoning_effort),
# api-docs.deepseek.com (thinking / reasoning_effort), openrouter.ai/docs (reasoning).
REASONING: dict[str, dict[str, dict[str, Any]]] = {
    "openai": {
        "off": {"reasoning_effort": "minimal"},
        "low": {"reasoning_effort": "low"},
    },
    "deepseek": {  # thinking is on by default; "thinking" wins over reasoning_effort
        "off": {"thinking": {"type": "disabled"}},
        "low": {"thinking": {"type": "enabled"}, "reasoning_effort": "low"},
    },
    "openrouter": {
        "off": {"reasoning": {"enabled": False}},
        "low": {"reasoning": {"effort": "low"}},
    },
}
# OpenAI models that think. They take reasoning_effort and max_completion_tokens and
# reject a temperature other than the default; other OpenAI models reject reasoning_effort.
OPENAI_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5")
USAGE_VENDORS = frozenset({"openai", "deepseek", "openrouter"})  # send include_usage
LOW_DETAIL_VENDORS = frozenset({"openai", "deepseek"})  # honour "detail": "low"


class OpenAICompatProvider(HttpProvider):
    def _openai_reasoning_model(self) -> bool:
        return self.spec.vendor == "openai" and self.spec.model.startswith(
            OPENAI_REASONING_PREFIXES
        )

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
        vendor = self.spec.vendor
        if not self.spec.base_url:
            raise ProviderError("no base URL: set OPENAI_COMPAT_BASE_URL for openai-compatible")
        content: str | list[dict[str, Any]] = prompt
        if images:
            parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for img in images:
                image_url: dict[str, Any] = {
                    "url": "data:image/jpeg;base64," + base64.b64encode(img).decode("ascii")
                }
                if image_detail == "low" and vendor in LOW_DETAIL_VENDORS:
                    image_url["detail"] = "low"
                parts.append({"type": "image_url", "image_url": image_url})
            content = parts
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})

        body: dict[str, Any] = {"model": self.spec.model, "messages": messages, "stream": True}
        thinking_openai = self._openai_reasoning_model()
        if thinking_openai:
            body["max_completion_tokens"] = max_tokens
        else:
            body["max_tokens"] = max_tokens
            body["temperature"] = temperature
        if vendor in USAGE_VENDORS:
            body["stream_options"] = {"include_usage": True}
        if reasoning != "default" and (vendor != "openai" or thinking_openai):
            body.update(REASONING.get(vendor, {}).get(reasoning, {}))

        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        return f"{self.spec.base_url}/chat/completions", headers, body

    async def _events(self, response: httpx.Response) -> AsyncIterator[str | Usage]:
        async for ev in sse_data(response):
            if ev.data.strip() == "[DONE]":
                return  # anything after [DONE] is ignored
            try:
                obj = json.loads(ev.data)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            raise_stream_error(obj, self._key)
            choices = obj.get("choices") or []
            if choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta") or {}
                text = delta.get("content")  # reasoning_content / reasoning are never returned
                if isinstance(text, str) and text:
                    yield text
            usage = obj.get("usage")
            if isinstance(usage, dict):
                yield Usage(usage.get("prompt_tokens"), usage.get("completion_tokens"))
