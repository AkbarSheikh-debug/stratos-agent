"""Provider spec parsing, the Provider interface, stream metrics and ProviderError."""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict

CoordSpace = Literal["pixels", "norm1000"]
Reasoning = Literal["off", "low", "default"]
ImageDetail = Literal["low", "auto"]

PAID_VENDORS: frozenset[str] = frozenset(
    {"openai", "anthropic", "gemini", "openrouter", "deepseek"}
)
LOCAL_VENDORS: frozenset[str] = frozenset({"ollama", "lmstudio", "vllm"})

# vendor -> (default base URL, env var holding the key or None)
VENDOR_TABLE: dict[str, tuple[str, str | None]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "anthropic": ("https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta", "GEMINI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "ollama": ("http://127.0.0.1:11434", None),
    "lmstudio": ("http://127.0.0.1:1234/v1", None),
    "vllm": ("http://127.0.0.1:8000/v1", None),
    "openai-compatible": ("", "OPENAI_COMPAT_API_KEY"),  # key optional, base URL from env/config
    "fake": ("", None),
}
VENDORS: tuple[str, ...] = tuple(VENDOR_TABLE)

_NORM1000_OLLAMA_HINTS = ("qwen", "holo")
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


class ProviderError(Exception):
    """A provider call failed. Carries an optional HTTP status and a short message.

    The message never contains an API key value.
    """

    def __init__(self, message: str, status: int | None = None) -> None:
        self.message = message
        self.status = status
        super().__init__(f"HTTP {status}: {message}" if status is not None else message)


def _ollama_base() -> str:
    host = os.environ.get("OLLAMA_HOST", "").strip()
    if not host:
        return VENDOR_TABLE["ollama"][0]
    if "://" not in host:
        host = "http://" + host
    parts = urlsplit(host)
    netloc = parts.netloc.replace("0.0.0.0", "127.0.0.1")  # a bind address, not a target
    if parts.port is None:
        netloc += ":11434"
    return f"{parts.scheme}://{netloc}{parts.path}".rstrip("/")


def default_coord_space(vendor: str, model: str) -> CoordSpace:
    if vendor == "gemini":
        return "norm1000"
    if vendor == "ollama" and any(h in model.lower() for h in _NORM1000_OLLAMA_HINTS):
        return "norm1000"
    return "pixels"


class ProviderSpec(BaseModel):
    """A parsed "vendor:model" string."""

    model_config = ConfigDict(frozen=True)

    vendor: str
    model: str
    base_url: str
    key_env: str | None
    coord_space: CoordSpace

    @classmethod
    def parse(cls, text: str, *, base_url: str | None = None) -> ProviderSpec:
        vendor, sep, model = text.strip().partition(":")  # first colon only
        vendor = vendor.lower()
        if vendor not in VENDOR_TABLE:
            raise ValueError(
                f"unknown vendor {vendor!r} in {text!r}; valid vendors: {', '.join(VENDORS)}"
            )
        if not sep or not model:
            raise ValueError(f"provider must look like 'vendor:model', got {text!r}")
        default_base, key_env = VENDOR_TABLE[vendor]
        if base_url is None:
            if vendor == "ollama":
                base_url = _ollama_base()
            elif vendor == "openai-compatible":
                base_url = os.environ.get("OPENAI_COMPAT_BASE_URL", "")
            else:
                base_url = default_base
        return cls(
            vendor=vendor,
            model=model,
            base_url=base_url.rstrip("/"),
            key_env=key_env,
            coord_space=default_coord_space(vendor, model),
        )

    @property
    def paid(self) -> bool:
        """True when calls cost money and must go through the budget ledger.

        An openai-compatible endpoint counts as paid unless it is on this machine.
        """
        if self.vendor in PAID_VENDORS:
            return True
        if self.vendor == "openai-compatible":
            return (urlsplit(self.base_url).hostname or "") not in _LOOPBACK_HOSTS
        return False

    def __str__(self) -> str:
        return f"{self.vendor}:{self.model}"


@dataclass
class StreamMetrics:
    """Timing and size of the last stream. Token counts are None if the vendor sent none."""

    request_start: float = 0.0  # wall clock, seconds since the epoch
    ttft_ms: float | None = None
    total_ms: float | None = None
    chunks: int = 0
    chars: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass
class Usage:
    """A usage report read from a stream. Later reports fill in or replace earlier fields."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class Provider(ABC):
    """A streaming text model. Implementations never retry once a stream has started."""

    spec: ProviderSpec
    last_metrics: StreamMetrics

    @abstractmethod
    def stream_text(
        self,
        system: str,
        prompt: str,
        images: Sequence[bytes] = (),
        max_tokens: int = 512,
        temperature: float = 0.0,
        reasoning: Reasoning = "default",
        image_detail: ImageDetail = "auto",
    ) -> AsyncIterator[str]:
        """Yield the reply text piece by piece. Raises ProviderError("empty reply") on no text."""

    async def warm(self) -> None:
        """Load the model ahead of the first real call. Default: nothing to do."""

    async def complete(
        self,
        system: str,
        prompt: str,
        images: Sequence[bytes] = (),
        max_tokens: int = 512,
        temperature: float = 0.0,
        reasoning: Reasoning = "default",
        image_detail: ImageDetail = "auto",
    ) -> str:
        """Convenience: join the whole stream into one string."""
        stream = self.stream_text(
            system, prompt, images, max_tokens, temperature, reasoning, image_detail
        )
        return "".join([piece async for piece in stream])


_KEYISH = re.compile(r"\b(sk|key|AIza)[-_A-Za-z0-9*.]{6,}")


def scrub(text: str, *secrets: str | None) -> str:
    """Remove secret values, and anything that looks like an API key, from a message."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return _KEYISH.sub("***", text)
