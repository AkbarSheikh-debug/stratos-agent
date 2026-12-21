"""Shared streaming machinery for HTTP adapters.

HttpProvider.stream_text is the only path to the network, so every paid call passes the
budget ledger. Adapters supply two things: the request (_build) and a parser that turns
the response into text pieces and Usage reports (_events).
"""

from __future__ import annotations

import asyncio
import json
import time
from abc import abstractmethod
from collections.abc import AsyncIterator, Sequence
from typing import Any
from urllib.parse import urlsplit

import httpx

from stratos.providers.base import (
    ImageDetail,
    Provider,
    ProviderError,
    ProviderSpec,
    Reasoning,
    StreamMetrics,
    Usage,
    scrub,
)
from stratos.providers.budget import CHARS_PER_TOKEN, IMAGE_TOKENS, BudgetLedger, default_ledger

TIMEOUT = httpx.Timeout(60.0, connect=5.0)
_ERROR_BODY_LIMIT = 300

_shared: tuple[asyncio.AbstractEventLoop, httpx.AsyncClient] | None = None


def shared_client() -> httpx.AsyncClient:
    """One AsyncClient for all adapters on the running event loop."""
    global _shared
    loop = asyncio.get_running_loop()
    if _shared is None or _shared[0] is not loop or _shared[1].is_closed:
        _shared = (loop, httpx.AsyncClient(timeout=TIMEOUT))
    return _shared[1]


Request = tuple[str, dict[str, str], dict[str, Any]]


class HttpProvider(Provider):
    def __init__(
        self,
        spec: ProviderSpec,
        key: str | None = None,
        client: httpx.AsyncClient | None = None,
        ledger: BudgetLedger | None = None,
    ) -> None:
        self.spec = spec
        self._key = key
        self._client = client
        self._ledger = ledger
        self.last_metrics = StreamMetrics()

    @property
    def client(self) -> httpx.AsyncClient:
        return self._client if self._client is not None else shared_client()

    @property
    def ledger(self) -> BudgetLedger:
        return self._ledger if self._ledger is not None else default_ledger()

    @abstractmethod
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
        """Return (url, headers, json body)."""

    @abstractmethod
    def _events(self, response: httpx.Response) -> AsyncIterator[str | Usage]:
        """Yield text pieces and usage reports from a 200 response."""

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
        spec = self.spec
        est_chars = (
            len(system) + len(prompt) + len(images) * IMAGE_TOKENS[image_detail] * CHARS_PER_TOKEN
        )
        res = self.ledger.before_call(
            spec.vendor, spec.model, est_chars, max_tokens, paid=spec.paid
        )
        url, headers, body = self._build(
            system, prompt, images, res.max_tokens, temperature, reasoning, image_detail
        )
        metrics = StreamMetrics(request_start=time.time())
        self.last_metrics = metrics
        t0 = time.perf_counter()
        usage = Usage()
        response: httpx.Response | None = None
        try:
            response = await self._send(url, headers, body)
            if response.status_code >= 400:
                await self._raise_for_status(response)
            async for item in self._events(response):
                if isinstance(item, Usage):
                    if item.prompt_tokens is not None:
                        usage.prompt_tokens = item.prompt_tokens
                    if item.completion_tokens is not None:
                        usage.completion_tokens = item.completion_tokens
                    continue
                if not item:
                    continue
                if metrics.ttft_ms is None:
                    metrics.ttft_ms = (time.perf_counter() - t0) * 1000.0
                metrics.chunks += 1
                metrics.chars += len(item)
                yield item
            metrics.total_ms = (time.perf_counter() - t0) * 1000.0
            if metrics.chars == 0:
                raise ProviderError("empty reply")
        except httpx.TimeoutException:
            raise ProviderError("timeout") from None
        except httpx.HTTPError as exc:
            raise ProviderError(scrub(f"network error: {type(exc).__name__}", self._key)) from None
        finally:
            if metrics.total_ms is None:
                metrics.total_ms = (time.perf_counter() - t0) * 1000.0
            metrics.prompt_tokens = usage.prompt_tokens
            metrics.completion_tokens = usage.completion_tokens
            if response is not None:
                await response.aclose()
            if response is not None and response.status_code < 400:
                self.ledger.after_call(
                    res, usage.prompt_tokens, usage.completion_tokens, metrics.chars
                )
            else:
                self.ledger.cancel(res)

    async def _send(
        self, url: str, headers: dict[str, str], body: dict[str, Any]
    ) -> httpx.Response:
        """Send once; retry once only if the connection failed before any byte was sent."""
        request = self.client.build_request("POST", url, headers=headers, json=body)
        for attempt in range(2):
            try:
                return await self.client.send(request, stream=True)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if attempt == 1:
                    host = urlsplit(url).netloc
                    raise ProviderError(f"cannot connect to {host}") from None
        raise AssertionError("unreachable")

    async def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code
        raw = await response.aread()
        detail = _error_detail(raw)
        spec = self.spec
        if status == 401:
            hint = f"check {spec.key_env}" if spec.key_env else "check the server's key"
            message = f"unauthorized, {hint}"
        elif status == 403:
            message = "forbidden: the key cannot use this model"
        elif status == 404:
            message = f"not found: unknown model {spec.model!r}?"
        elif status == 429:
            message = "rate limited or out of quota"
        else:
            message = detail or response.reason_phrase or "request failed"
        if detail and status != 401 and detail not in message:  # 401 bodies may echo key parts
            message = f"{message} ({detail})"
        raise ProviderError(scrub(message, self._key)[:_ERROR_BODY_LIMIT], status=status)


def _error_detail(raw: bytes) -> str:
    text = raw[:2000].decode("utf-8", errors="replace").strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return text[:200]
    if isinstance(obj, list) and obj:
        obj = obj[0]
    if isinstance(obj, dict):
        err = obj.get("error", obj)
        if isinstance(err, dict):
            return str(err.get("message") or err.get("type") or "")[:200]
        if isinstance(err, str):
            return err[:200]
    return ""


def raise_stream_error(obj: dict[str, Any], key: str | None) -> None:
    """Raise ProviderError if a parsed stream object carries an error."""
    err = obj.get("error")
    if not err:
        return
    if isinstance(err, dict):
        message = str(err.get("message") or err.get("type") or "error")
        code = err.get("code")
        status = code if isinstance(code, int) else None
    else:
        message, status = str(err), None
    raise ProviderError(scrub(f"stream error: {message}", key)[:_ERROR_BODY_LIMIT], status=status)
