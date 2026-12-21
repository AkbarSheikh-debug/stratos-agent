"""Stage 2: streaming providers over raw httpx, SSE/NDJSON parsing, keys, budget, ping, demo.

No network: every HTTP call goes to an httpx.MockTransport.
"""

from __future__ import annotations

import asyncio
import json
import random
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from stratos.providers.base import ProviderError, ProviderSpec
from stratos.providers.budget import BudgetExceeded, BudgetLedger, summarize_usage
from stratos.providers.fake import FakeProvider
from stratos.providers.http import HttpProvider, shared_client
from stratos.providers.keys import MissingKeyError, load_env_file, read_key
from stratos.providers.registry import make_provider
from stratos.providers.sse import SSEEvent, sse_data

ROOT = Path(__file__).resolve().parents[1]
SECRET = "sk-test-SECRET-VALUE-0001"
KEY_NAMES = [
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
]
EXPECTED = "Hello, world 世界!"

# ---------------------------------------------------------------- recorded bodies


def _sse(*objs: Any, done: bool = True, eol: str = "\n") -> bytes:
    out = "".join(
        f"data: {o if isinstance(o, str) else json.dumps(o, ensure_ascii=False)}{eol}{eol}"
        for o in objs
    )
    if done:
        out += f"data: [DONE]{eol}{eol}"
    return out.encode("utf-8")


def _chunk(content: str | None = None, finish: str | None = None, **extra: Any) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    if content is not None:
        delta["content"] = content
    delta.update(extra)
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1766400000,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        "usage": None,
    }


OPENAI_USAGE = {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}
OPENAI_BODY = _sse(
    _chunk("", role="assistant"),
    _chunk("Hello"),
    _chunk(", wor"),
    _chunk("ld 世界!"),
    _chunk(finish="stop"),
    {"id": "chatcmpl-1", "object": "chat.completion.chunk", "choices": [], "usage": OPENAI_USAGE},
)
OPENAI_BODY_NO_USAGE = _sse(
    _chunk("", role="assistant"), _chunk("Hello"), _chunk(", world 世界!"), _chunk(finish="stop")
)

_last = _chunk(" 世界!", finish="stop")
_last["usage"] = {
    "prompt_tokens": 30,
    "completion_tokens": 22,
    "total_tokens": 52,
    "prompt_cache_hit_tokens": 0,
    "prompt_cache_miss_tokens": 30,
    "completion_tokens_details": {"reasoning_tokens": 18},
}
DEEPSEEK_BODY = (
    b": keep-alive\n\n"
    + _sse(
        _chunk(None, role="assistant", reasoning_content=""),
        _chunk(None, reasoning_content="The user wants a greeting. "),
        done=False,
    )
    + b": keep-alive\n\n"
    + _sse(
        _chunk(None, reasoning_content="THINKING-SHOULD-NOT-APPEAR"),
        _chunk("Hello", reasoning_content=None),
        _chunk(", world"),
        _last,
    )
    + _sse(_chunk("AFTER-DONE-IGNORED"), done=False)
)

ANTHROPIC_BODY = "".join(
    f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
    for name, data in [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": "claude-haiku-5-5",
                    "stop_reason": None,
                    "usage": {"input_tokens": 25, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "HIDDEN"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("ping", {"type": "ping"}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "text_delta", "text": "Hello"},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "text_delta", "text": ", world 世界!"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 1}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 9},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
).encode("utf-8")

GEMINI_BODY = _sse(
    {
        "candidates": [{"content": {"parts": [{"text": "Hello"}], "role": "model"}, "index": 0}],
        "usageMetadata": {"promptTokenCount": 8, "totalTokenCount": 8},
        "modelVersion": "gemini-2.5-flash",
    },
    {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "pondering", "thought": True}, {"text": ", world 世界!"}],
                    "role": "model",
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 8,
            "candidatesTokenCount": 6,
            "thoughtsTokenCount": 4,
            "totalTokenCount": 18,
        },
    },
    done=False,
    eol="\r\n",
)

OLLAMA_BODY = "".join(
    json.dumps(o, ensure_ascii=False) + "\n"
    for o in [
        {
            "model": "qwen3-vl:8b",
            "message": {"role": "assistant", "content": "", "thinking": "HIDDEN"},
            "done": False,
        },
        {
            "model": "qwen3-vl:8b",
            "message": {"role": "assistant", "content": "Hello"},
            "done": False,
        },
        {
            "model": "qwen3-vl:8b",
            "message": {"role": "assistant", "content": ", world 世界!"},
            "done": False,
        },
        {
            "model": "qwen3-vl:8b",
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "total_duration": 123,
            "prompt_eval_count": 20,
            "eval_count": 7,
        },
    ]
).encode("utf-8")

# (spec, body, content type, expected prompt_tokens, expected completion_tokens)
CASES: dict[str, tuple[str, bytes, str, int | None, int | None]] = {
    "openai": ("openai:gpt-4o-mini", OPENAI_BODY, "text/event-stream", 12, 5),
    "openai-no-usage": (
        "lmstudio:qwen2.5-7b",
        OPENAI_BODY_NO_USAGE,
        "text/event-stream",
        None,
        None,
    ),
    "deepseek": ("deepseek:deepseek-flash", DEEPSEEK_BODY, "text/event-stream", 30, 22),
    "anthropic": ("anthropic:claude-haiku-5-5", ANTHROPIC_BODY, "text/event-stream", 25, 9),
    "gemini": ("gemini:gemini-2.5-flash", GEMINI_BODY, "text/event-stream", 8, 10),
    "ollama": ("ollama:qwen3-vl:8b", OLLAMA_BODY, "application/x-ndjson", 20, 7),
}

# ---------------------------------------------------------------- helpers


class ChunkStream(httpx.AsyncByteStream):
    def __init__(
        self, pieces: list[bytes], delay: float = 0.0, fail_after: int | None = None
    ) -> None:
        self.pieces = pieces
        self.delay = delay
        self.fail_after = fail_after

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for i, piece in enumerate(self.pieces):
            if self.fail_after is not None and i >= self.fail_after:
                raise httpx.ReadError("connection dropped")
            if self.delay:
                await asyncio.sleep(self.delay)
            yield piece


def split(body: bytes, size: int | str | None) -> list[bytes]:
    if size is None:
        return [body]
    if size == "random":
        rng = random.Random(1234)
        out, i = [], 0
        while i < len(body):
            n = rng.randint(1, 23)
            out.append(body[i : i + n])
            i += n
        return out
    assert isinstance(size, int)
    return [body[i : i + size] for i in range(0, len(body), size)]


class Recorder:
    """A MockTransport handler that records requests and replies with a canned body."""

    def __init__(
        self,
        body: bytes = b"",
        status: int = 200,
        content_type: str = "text/event-stream",
        size: int | str | None = None,
        delay: float = 0.0,
        fail_after: int | None = None,
    ) -> None:
        self.body = body
        self.status = status
        self.content_type = content_type
        self.size = size
        self.delay = delay
        self.fail_after = fail_after
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        stream = ChunkStream(split(self.body, self.size), self.delay, self.fail_after)
        return httpx.Response(
            self.status, headers={"content-type": self.content_type}, stream=stream
        )

    def json(self, index: int = 0) -> dict[str, Any]:
        result: dict[str, Any] = json.loads(self.requests[index].content)
        return result

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self))


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in KEY_NAMES:
        monkeypatch.setenv(name, SECRET)


@pytest.fixture
def ledger(tmp_path: Path) -> BudgetLedger:
    return BudgetLedger(budget_tokens=1_000_000, log_path=tmp_path / "usage.jsonl")


def build(spec: str, rec: Recorder, ledger: BudgetLedger) -> HttpProvider:
    provider = make_provider(spec, client=rec.client(), ledger=ledger)
    assert isinstance(provider, HttpProvider)
    return provider


async def collect(provider: Any, **kwargs: Any) -> list[str]:
    kwargs.setdefault("system", "Be brief.")
    kwargs.setdefault("prompt", "Say hello.")
    return [piece async for piece in provider.stream_text(**kwargs)]


# ---------------------------------------------------------------- spec parsing


def test_spec_splits_on_first_colon_only() -> None:
    spec = ProviderSpec.parse("ollama:qwen3-vl:8b")
    assert (spec.vendor, spec.model, spec.coord_space) == ("ollama", "qwen3-vl:8b", "norm1000")
    assert spec.key_env is None
    assert not spec.paid


def test_spec_defaults() -> None:
    spec = ProviderSpec.parse("anthropic:claude-haiku-5-5")
    assert spec.coord_space == "pixels"
    assert spec.base_url == "https://api.anthropic.com/v1"
    assert spec.key_env == "ANTHROPIC_API_KEY"
    assert spec.paid
    assert ProviderSpec.parse("gemini:gemini-2.5-flash").coord_space == "norm1000"
    assert ProviderSpec.parse("ollama:llama3.2").coord_space == "pixels"
    assert ProviderSpec.parse("ollama:Holo1.5-7B").coord_space == "norm1000"
    assert ProviderSpec.parse("deepseek:deepseek-flash").base_url == "https://api.deepseek.com"
    for vendor in ("openai", "deepseek", "openrouter", "lmstudio", "vllm", "openai-compatible"):
        assert ProviderSpec.parse(f"{vendor}:m").coord_space == "pixels"


def test_spec_unknown_vendor_lists_valid_ones() -> None:
    with pytest.raises(ValueError) as exc:
        ProviderSpec.parse("acme:model-1")
    assert "acme" in str(exc.value)
    for vendor in ("openai", "anthropic", "gemini", "deepseek", "ollama", "fake"):
        assert vendor in str(exc.value)
    with pytest.raises(ValueError):
        ProviderSpec.parse("openai")


def test_ollama_host_and_compat_base_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0")
    assert ProviderSpec.parse("ollama:x").base_url == "http://127.0.0.1:11434"
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "https://llm.example.com/v1/")
    spec = ProviderSpec.parse("openai-compatible:m")
    assert spec.base_url == "https://llm.example.com/v1"
    assert spec.paid  # a remote endpoint is budgeted
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "http://localhost:9000/v1")
    assert not ProviderSpec.parse("openai-compatible:m").paid


# ---------------------------------------------------------------- recorded streams


@pytest.mark.parametrize("size", [None, 1, 7, "random"], ids=["whole", "1B", "7B", "random"])
@pytest.mark.parametrize("case", list(CASES))
async def test_recorded_stream_text_and_usage(
    case: str, size: int | str | None, keys: None, ledger: BudgetLedger
) -> None:
    spec, body, ctype, prompt_tokens, completion_tokens = CASES[case]
    rec = Recorder(body, content_type=ctype, size=size)
    provider = build(spec, rec, ledger)
    pieces = await collect(provider)
    assert "".join(pieces) == EXPECTED
    m = provider.last_metrics
    assert (m.prompt_tokens, m.completion_tokens) == (prompt_tokens, completion_tokens)
    assert m.chars == len(EXPECTED)
    assert m.chunks == len(pieces)
    assert len(rec.requests) == 1


async def test_deepseek_hides_reasoning_and_ignores_after_done(
    keys: None, ledger: BudgetLedger
) -> None:
    rec = Recorder(DEEPSEEK_BODY, size=3)
    text = "".join(await collect(build("deepseek:deepseek-flash", rec, ledger)))
    assert "THINKING" not in text and "greeting" not in text
    assert "AFTER-DONE" not in text
    assert text == EXPECTED


async def test_multibyte_char_split_across_two_packets(keys: None, ledger: BudgetLedger) -> None:
    body = _sse(_chunk("A世B"))
    cut = body.index("世".encode()) + 1  # inside the 3-byte character

    def two_packets(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkStream([body[:cut], body[cut:]]))

    client = httpx.AsyncClient(transport=httpx.MockTransport(two_packets))
    provider = make_provider("openai:gpt-4o-mini", client=client, ledger=ledger)
    assert "".join(await collect(provider)) == "A世B"


async def test_sse_parser_events_comments_and_fields() -> None:
    body = (
        b": comment\nid: 7\nretry: 1000\nevent: hello\ndata: line one\ndata: line two\n\n"
        b"data:no-space\r\n\r\n: trailing comment\ndata: tail"
    )

    def handler(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkStream(split(body, 2)))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client, client.stream("GET", "http://x/") as resp:
        events = [ev async for ev in sse_data(resp)]
    assert events == [
        SSEEvent("hello", "line one\nline two"),
        SSEEvent(None, "no-space"),
        SSEEvent(None, "tail"),
    ]


# ---------------------------------------------------------------- request shapes


REASONING_OFF: dict[str, Callable[[dict[str, Any]], bool]] = {
    "openai:gpt-5-mini": lambda b: (
        b["reasoning_effort"] == "minimal"
        and "temperature" not in b
        and b["max_completion_tokens"] == 16
    ),
    "deepseek:deepseek-flash": lambda b: b["thinking"] == {"type": "disabled"},
    "openrouter:qwen/qwen3-32b": lambda b: b["reasoning"] == {"enabled": False},
    "anthropic:claude-haiku-5-5": lambda b: b["thinking"] == {"type": "disabled"},
    "gemini:gemini-2.5-flash": lambda b: (
        b["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    ),
    "ollama:qwen3-vl:8b": lambda b: b["think"] is False,
    "lmstudio:qwen2.5-7b": lambda b: (
        not {"reasoning_effort", "thinking", "reasoning", "think"} & set(b)
    ),
    "openai:gpt-4o-mini": lambda b: "reasoning_effort" not in b and b["max_tokens"] == 16,
}


def _body_for(spec: str) -> tuple[bytes, str]:
    vendor = spec.split(":", 1)[0]
    if vendor == "anthropic":
        return ANTHROPIC_BODY, "text/event-stream"
    if vendor == "gemini":
        return GEMINI_BODY, "text/event-stream"
    if vendor == "ollama":
        return OLLAMA_BODY, "application/x-ndjson"
    return OPENAI_BODY, "text/event-stream"


@pytest.mark.parametrize("spec", list(REASONING_OFF))
async def test_reasoning_off_reaches_request_body(
    spec: str, keys: None, ledger: BudgetLedger
) -> None:
    body, ctype = _body_for(spec)
    rec = Recorder(body, content_type=ctype)
    await collect(build(spec, rec, ledger), max_tokens=16, reasoning="off")
    assert REASONING_OFF[spec](rec.json()), rec.json()


@pytest.mark.parametrize(
    "spec",
    [
        "deepseek:deepseek-flash",
        "anthropic:claude-haiku-5-5",
        "gemini:gemini-2.5-flash",
        "ollama:qwen3-vl:8b",
        "openai:gpt-5-mini",
        "openrouter:x/y",
    ],
)
async def test_reasoning_default_sends_nothing_extra(
    spec: str, keys: None, ledger: BudgetLedger
) -> None:
    body, ctype = _body_for(spec)
    rec = Recorder(body, content_type=ctype)
    await collect(build(spec, rec, ledger))
    sent = rec.json()
    assert not {"reasoning_effort", "thinking", "reasoning", "think"} & set(sent)
    assert "thinkingConfig" not in sent.get("generationConfig", {})


async def test_reasoning_low_shapes(keys: None, ledger: BudgetLedger) -> None:
    rec = Recorder(OPENAI_BODY)
    await collect(build("deepseek:deepseek-flash", rec, ledger), reasoning="low")
    assert rec.json()["reasoning_effort"] == "low"
    assert rec.json()["thinking"] == {"type": "enabled"}
    rec = Recorder(OLLAMA_BODY, content_type="application/x-ndjson")
    await collect(build("ollama:qwen3-vl:8b", rec, ledger), reasoning="low")
    assert rec.json()["think"] == "low"


@pytest.mark.parametrize(
    ("spec", "wants_usage"),
    [
        ("openai:gpt-4o-mini", True),
        ("deepseek:deepseek-flash", True),
        ("openrouter:a/b", True),
        ("lmstudio:m", False),
        ("vllm:m", False),
    ],
)
async def test_include_usage_only_for_some_vendors(
    spec: str, wants_usage: bool, keys: None, ledger: BudgetLedger
) -> None:
    rec = Recorder(OPENAI_BODY)
    await collect(build(spec, rec, ledger))
    sent = rec.json()
    assert ("stream_options" in sent) is wants_usage
    if wants_usage:
        assert sent["stream_options"] == {"include_usage": True}
    assert sent["stream"] is True


@pytest.mark.parametrize(
    ("spec", "low_sent"),
    [
        ("openai:gpt-4o-mini", True),
        ("deepseek:deepseek-flash", True),
        ("openrouter:a/b", False),
        ("lmstudio:m", False),
    ],
)
async def test_image_detail_low_only_for_openai_and_deepseek(
    spec: str, low_sent: bool, keys: None, ledger: BudgetLedger
) -> None:
    rec = Recorder(OPENAI_BODY)
    await collect(build(spec, rec, ledger), images=[b"\xff\xd8jpeg"], image_detail="low")
    sent = rec.json()
    part = sent["messages"][-1]["content"][1]
    assert part["type"] == "image_url"
    assert part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert ("detail" in part["image_url"]) is low_sent
    assert sent["messages"][0] == {"role": "system", "content": "Be brief."}


async def test_request_shapes_and_headers(keys: None, ledger: BudgetLedger) -> None:
    img = [b"\xff\xd8jpeg"]
    rec = Recorder(ANTHROPIC_BODY)
    await collect(build("anthropic:claude-haiku-5-5", rec, ledger), images=img)
    req, sent = rec.requests[0], rec.json()
    assert str(req.url) == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == SECRET
    assert req.headers["anthropic-version"] == "2023-06-01"
    assert sent["system"] == "Be brief." and sent["stream"] is True
    assert sent["messages"][0]["content"][0]["source"]["media_type"] == "image/jpeg"

    rec = Recorder(GEMINI_BODY)
    await collect(build("gemini:gemini-2.5-flash", rec, ledger), images=img, max_tokens=33)
    req, sent = rec.requests[0], rec.json()
    assert str(req.url) == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:streamGenerateContent?alt=sse"
    )
    assert req.headers["x-goog-api-key"] == SECRET
    assert SECRET not in str(req.url)
    assert sent["systemInstruction"] == {"parts": [{"text": "Be brief."}]}
    assert sent["contents"][0]["parts"][1]["inline_data"]["mime_type"] == "image/jpeg"
    assert sent["generationConfig"] == {"maxOutputTokens": 33, "temperature": 0.0}

    rec = Recorder(OLLAMA_BODY, content_type="application/x-ndjson")
    await collect(build("ollama:qwen3-vl:8b", rec, ledger), images=img, max_tokens=40)
    req, sent = rec.requests[0], rec.json()
    assert str(req.url) == "http://127.0.0.1:11434/api/chat"
    assert "authorization" not in req.headers
    assert sent["keep_alive"] == "10m"
    assert sent["options"] == {"temperature": 0.0, "num_predict": 40}
    assert sent["messages"][-1]["images"] and sent["stream"] is True

    rec = Recorder(OPENAI_BODY)
    await collect(build("deepseek:deepseek-flash", rec, ledger))
    assert str(rec.requests[0].url) == "https://api.deepseek.com/chat/completions"
    assert rec.requests[0].headers["authorization"] == f"Bearer {SECRET}"


async def test_ollama_warm_sends_one_token_request(ledger: BudgetLedger) -> None:
    rec = Recorder(b'{"done": true}', content_type="application/json")
    provider = build("ollama:qwen3-vl:8b", rec, ledger)
    await provider.warm()
    sent = rec.json()
    assert sent["options"]["num_predict"] == 1 and sent["stream"] is False


# ---------------------------------------------------------------- errors, keys, timing


def test_missing_key_names_variable_and_hides_values(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in KEY_NAMES:
        monkeypatch.setenv(name, SECRET)
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    with pytest.raises(MissingKeyError) as exc:
        make_provider("deepseek:deepseek-flash")
    assert "DEEPSEEK_API_KEY" in str(exc.value)
    assert SECRET not in str(exc.value)
    assert isinstance(exc.value, ProviderError)
    assert read_key("ollama") is None and read_key("lmstudio") is None
    make_provider("ollama:qwen3-vl:8b")  # local vendors need no key


async def test_http_401_becomes_provider_error_without_key(
    keys: None, ledger: BudgetLedger
) -> None:
    body = json.dumps(
        {"error": {"message": f"Incorrect API key provided: {SECRET}", "type": "auth"}}
    ).encode()
    rec = Recorder(body, status=401, content_type="application/json")
    with pytest.raises(ProviderError) as exc:
        await collect(build("openai:gpt-4o-mini", rec, ledger))
    assert exc.value.status == 401
    assert "OPENAI_API_KEY" in str(exc.value)
    assert SECRET not in str(exc.value) and "sk-test" not in str(exc.value)
    assert ledger.used == 0 and ledger.reserved == 0
    assert not ledger.log_path.exists()  # a refused call costs nothing and is not logged


@pytest.mark.parametrize(("status", "word"), [(404, "model"), (429, "rate"), (500, "boom")])
async def test_other_http_errors(status: int, word: str, keys: None, ledger: BudgetLedger) -> None:
    rec = Recorder(
        b'{"error": {"message": "boom"}}', status=status, content_type="application/json"
    )
    with pytest.raises(ProviderError) as exc:
        await collect(build("deepseek:deepseek-flash", rec, ledger))
    assert exc.value.status == status
    assert word in str(exc.value)


async def test_ttft_measured_and_below_total(keys: None, ledger: BudgetLedger) -> None:
    rec = Recorder(OPENAI_BODY, size=40, delay=0.005)
    provider = build("openai:gpt-4o-mini", rec, ledger)
    await collect(provider)
    m = provider.last_metrics
    assert m.ttft_ms is not None and m.total_ms is not None
    assert 0 < m.ttft_ms < m.total_ms
    assert m.request_start > 0


@pytest.mark.parametrize("case", ["openai", "anthropic", "gemini", "ollama"])
async def test_stream_without_text_raises_empty_reply(
    case: str, keys: None, ledger: BudgetLedger
) -> None:
    empty = {
        "openai": _sse(_chunk("", role="assistant"), _chunk(finish="length")),
        "anthropic": b'event: message_start\ndata: {"type":"message_start","message":'
        b'{"usage":{"input_tokens":5,"output_tokens":1}}}\n\n'
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        "gemini": _sse(
            {"candidates": [{"content": {"parts": [{"text": "x", "thought": True}]}}]}, done=False
        ),
        "ollama": b'{"message":{"content":""},"done":true,"eval_count":0}\n',
    }[case]
    spec, _, ctype, _, _ = CASES[case]
    rec = Recorder(empty, content_type=ctype)
    with pytest.raises(ProviderError) as exc:
        await collect(build(spec, rec, ledger))
    assert exc.value.message == "empty reply"


async def test_anthropic_error_event_raises(keys: None, ledger: BudgetLedger) -> None:
    body = (
        b'event: error\ndata: {"type":"error","error":{"type":"overloaded_error",'
        b'"message":"Overloaded"}}\n\n'
    )
    with pytest.raises(ProviderError) as exc:
        await collect(build("anthropic:claude-haiku-5-5", Recorder(body), ledger))
    assert exc.value.status == 529 and "Overloaded" in str(exc.value)


async def test_one_retry_only_for_connection_errors(keys: None, ledger: BudgetLedger) -> None:
    attempts: list[int] = []

    def flaky(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, stream=ChunkStream([OPENAI_BODY]))

    provider = make_provider(
        "deepseek:deepseek-flash",
        client=httpx.AsyncClient(transport=httpx.MockTransport(flaky)),
        ledger=ledger,
    )
    assert "".join(await collect(provider)) == EXPECTED
    assert len(attempts) == 2

    attempts.clear()

    def down(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        raise httpx.ConnectError("refused", request=request)

    provider = make_provider(
        "deepseek:deepseek-flash",
        client=httpx.AsyncClient(transport=httpx.MockTransport(down)),
        ledger=ledger,
    )
    with pytest.raises(ProviderError, match="cannot connect"):
        await collect(provider)
    assert len(attempts) == 2
    assert ledger.reserved == 0


async def test_no_retry_once_stream_started(keys: None, ledger: BudgetLedger) -> None:
    rec = Recorder(OPENAI_BODY, size=50, fail_after=3)
    with pytest.raises(ProviderError):
        await collect(build("deepseek:deepseek-flash", rec, ledger))
    assert len(rec.requests) == 1
    assert ledger.reserved == 0
    # the call reached the vendor, so it is recorded (estimated, no usage report arrived)
    assert json.loads(ledger.log_path.read_text())["estimated"] is True


async def test_timeout_maps_to_provider_error(keys: None, ledger: BudgetLedger) -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    provider = make_provider(
        "deepseek:deepseek-flash",
        client=httpx.AsyncClient(transport=httpx.MockTransport(slow)),
        ledger=ledger,
    )
    with pytest.raises(ProviderError) as exc:
        await collect(provider)
    assert exc.value.message == "timeout"


async def test_shared_client_is_reused() -> None:
    assert shared_client() is shared_client()
    provider = make_provider("ollama:x")
    assert isinstance(provider, HttpProvider)
    assert provider.client is shared_client()
    await shared_client().aclose()


# ---------------------------------------------------------------- fake provider


async def test_fake_provider_chunks_and_timing() -> None:
    fake = FakeProvider("click 3\nsay done", chunk_sizes=[1, 7], delay_ms=1, ttft_ms=5)
    pieces = [p async for p in fake.stream_text("s", "p", max_tokens=9, reasoning="off")]
    assert "".join(pieces) == "click 3\nsay done"
    assert [len(p) for p in pieces[:4]] == [1, 7, 1, 7]
    m = fake.last_metrics
    assert m.ttft_ms is not None and m.total_ms is not None and m.ttft_ms >= 4
    assert m.ttft_ms < m.total_ms
    assert fake.calls[0].max_tokens == 9 and fake.calls[0].reasoning == "off"

    rnd = FakeProvider("abcdefghijklmnopqrstuvwxyz" * 3, chunk_sizes="random", seed=3)
    assert "".join(await collect(rnd)) == "abcdefghijklmnopqrstuvwxyz" * 3
    with pytest.raises(ProviderError, match="empty reply"):
        await collect(FakeProvider(""))
    assert isinstance(make_provider("fake:hi there"), FakeProvider)


# ---------------------------------------------------------------- budget


async def test_budget_blocks_before_any_request(keys: None, tmp_path: Path) -> None:
    small = BudgetLedger(budget_tokens=50, log_path=tmp_path / "usage.jsonl")
    rec = Recorder(OPENAI_BODY)
    with pytest.raises(BudgetExceeded) as exc:
        await collect(build("deepseek:deepseek-flash", rec, small), max_tokens=64)
    assert rec.requests == []
    msg = str(exc.value)
    assert "0 of 50" in msg and "STRATOS_TOKEN_BUDGET" in msg
    assert isinstance(exc.value, ProviderError)
    assert small.reserved == 0


async def test_local_vendors_never_blocked(tmp_path: Path) -> None:
    zero = BudgetLedger(budget_tokens=0, log_path=tmp_path / "usage.jsonl")
    rec = Recorder(OLLAMA_BODY, content_type="application/x-ndjson")
    assert (
        "".join(await collect(build("ollama:qwen3-vl:8b", rec, zero), max_tokens=5000)) == EXPECTED
    )
    assert rec.json()["options"]["num_predict"] == 5000  # local calls are not capped
    assert not zero.log_path.exists()


async def test_usage_log_line_has_no_prompt_or_key(keys: None, tmp_path: Path) -> None:
    led = BudgetLedger(budget_tokens=10_000, log_path=tmp_path / "usage.jsonl", max_tokens_cap=64)
    rec = Recorder(DEEPSEEK_BODY)
    prompt = "PRIVATE-PROMPT-TEXT-42"
    await collect(
        build("deepseek:deepseek-flash", rec, led),
        prompt=prompt,
        max_tokens=1000,
        images=[b"\xff\xd8IMAGEBYTES"],
    )
    assert rec.json()["max_tokens"] == 64  # capped by the ledger
    raw = led.log_path.read_text(encoding="utf-8")
    assert prompt not in raw and SECRET not in raw and "IMAGEBYTES" not in raw
    record = json.loads(raw)
    assert set(record) == {
        "time",
        "vendor",
        "model",
        "prompt_tokens",
        "completion_tokens",
        "estimated",
    }
    assert record["prompt_tokens"] == 30 and record["completion_tokens"] == 22
    assert record["estimated"] is False
    assert led.used == 52 and led.reserved == 0


async def test_usage_estimated_when_vendor_sends_none(keys: None, ledger: BudgetLedger) -> None:
    rec = Recorder(OPENAI_BODY_NO_USAGE)
    await collect(build("openrouter:a/b", rec, ledger))
    record = json.loads(ledger.log_path.read_text())
    assert record["estimated"] is True
    assert record["completion_tokens"] == -(-len(EXPECTED) // 4)  # ceil(chars / 4)


def test_budget_ledger_accounting(tmp_path: Path) -> None:
    led = BudgetLedger(budget_tokens=100, log_path=tmp_path / "u.jsonl", max_tokens_cap=30)
    res = led.before_call("deepseek", "m", 40, 500)
    assert res.max_tokens == 30 and led.reserved == 40
    with pytest.raises(BudgetExceeded):
        led.before_call("deepseek", "m", 400, 30)  # 40 reserved + 100 + 30 > 100
    led.after_call(res, 10, 20)
    assert led.used == 30 and led.reserved == 0
    local = led.before_call("ollama", "m", 10**9, 10**6)
    assert local.max_tokens == 10**6 and led.after_call(local, 1, 1) is None
    rows = summarize_usage(tmp_path / "u.jsonl")
    assert rows == [
        {
            "vendor": "deepseek",
            "model": "m",
            "calls": 1,
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "estimated_calls": 0,
        }
    ]


def test_env_budget_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("STRATOS_TOKEN_BUDGET", raising=False)
    assert BudgetLedger(log_path=tmp_path / "u").budget_tokens == 5000
    monkeypatch.setenv("STRATOS_TOKEN_BUDGET", "1234")
    assert BudgetLedger(log_path=tmp_path / "u").budget_tokens == 1234


def test_load_env_file_never_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "# c\nGEMINI_API_KEY= 'abc'\nOPENAI_API_KEY=from-file\nEMPTY=\n", encoding="utf-8"
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    assert load_env_file(env) == ["GEMINI_API_KEY"]
    import os

    assert os.environ["GEMINI_API_KEY"] == "abc"
    assert os.environ["OPENAI_API_KEY"] == "from-env"


# ---------------------------------------------------------------- CLI: ping, usage, demo


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """Count (and refuse) every real HTTP send; run from an empty folder (no .env)."""
    sent: list[str] = []

    async def async_send(self: Any, request: httpx.Request, **_: Any) -> httpx.Response:
        sent.append(str(request.url))
        raise AssertionError(f"unexpected request to {request.url}")

    def sync_send(self: Any, request: httpx.Request, **_: Any) -> httpx.Response:
        sent.append(str(request.url))
        raise AssertionError(f"unexpected request to {request.url}")

    monkeypatch.setattr(httpx.AsyncClient, "send", async_send)
    monkeypatch.setattr(httpx.Client, "send", sync_send)
    monkeypatch.chdir(tmp_path)
    return sent


def test_ping_without_live_makes_zero_requests(
    no_network: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from stratos import cli

    monkeypatch.setenv("DEEPSEEK_API_KEY", SECRET)
    assert cli.main(["ping", "deepseek:deepseek-flash"]) == 0
    assert cli.main(["ping", "deepseek:deepseek-flash", "--vision"]) == 0
    out = capsys.readouterr().out
    assert no_network == []
    assert "dry run" in out and "max_tokens  16" in out and "max_tokens  8" in out
    assert "deepseek-flash" in out and "DEEPSEEK_API_KEY is set" in out
    assert SECRET not in out
    assert "--live" in out


def test_ping_bad_spec(capsys: pytest.CaptureFixture[str]) -> None:
    from stratos import cli

    assert cli.main(["ping", "nope:model"]) == 2
    assert "valid vendors" in capsys.readouterr().out


async def test_run_ping_pass_and_fail_reasons(
    keys: None, ledger: BudgetLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stratos.demos.ping import make_plan, run_ping, square_jpeg

    rec = Recorder(_sse(_chunk("ok"), {"choices": [], "usage": OPENAI_USAGE}))
    plan = make_plan("deepseek:deepseek-flash")
    result = await run_ping(plan, client=rec.client(), ledger=ledger)
    assert result.ok and result.reply == "ok"
    sent = rec.json()
    assert sent["max_tokens"] == 16 and sent["temperature"] == 0.0
    assert sent["thinking"] == {"type": "disabled"}
    assert sent["messages"][0]["content"] == "Reply with one word."
    assert result.metrics is not None and result.metrics.completion_tokens == 5

    vision = make_plan("deepseek:deepseek-flash", vision=True)
    assert vision.max_tokens == 8 and vision.image_detail == "low"
    rec = Recorder(_sse(_chunk("Red.")))
    assert (await run_ping(vision, client=rec.client(), ledger=ledger)).ok
    assert rec.json()["messages"][-1]["content"][1]["image_url"]["detail"] == "low"
    rec = Recorder(_sse(_chunk("Blue")))
    bad = await run_ping(vision, client=rec.client(), ledger=ledger)
    assert not bad.ok and "red" in bad.reason

    import io

    from PIL import Image

    with Image.open(io.BytesIO(square_jpeg())) as img:
        assert img.size == (256, 144) and img.format == "JPEG"
        r, g, b = img.getpixel((128, 72))  # type: ignore[misc]
        assert r > 180 and g < 60 and b < 60

    rec = Recorder(b"{}", status=401, content_type="application/json")
    assert (await run_ping(plan, client=rec.client(), ledger=ledger)).reason.startswith("401")
    rec = Recorder(b"{}", status=404, content_type="application/json")
    assert "404 unknown model" in (await run_ping(plan, client=rec.client(), ledger=ledger)).reason
    rec = Recorder(_sse(_chunk("")))
    assert (await run_ping(plan, client=rec.client(), ledger=ledger)).reason == "empty reply"
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    missing = await run_ping(plan, client=rec.client(), ledger=ledger)
    assert missing.reason.startswith("missing key") and "DEEPSEEK_API_KEY" in missing.reason


def test_usage_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from stratos import cli

    monkeypatch.chdir(tmp_path)
    assert cli.main(["usage"]) == 0
    assert "no usage recorded" in capsys.readouterr().out
    led = BudgetLedger(budget_tokens=10_000, log_path=tmp_path / "runs" / "usage.jsonl")
    for p, c in ((10, 5), (20, 7)):
        led.after_call(led.before_call("deepseek", "deepseek-flash", 40, 16), p, c)
    assert cli.main(["usage"]) == 0
    out = capsys.readouterr().out
    assert "deepseek" in out and "total: 42 tokens" in out


def test_demo_stream_paid_without_live_makes_zero_requests(
    no_network: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    from stratos import cli

    assert cli.main(["demo", "stream", "--provider", "deepseek:deepseek-flash"]) == 0
    assert (
        cli.main(
            [
                "demo",
                "stream",
                "--compare",
                "deepseek:deepseek-flash",
                "openai:gpt-4o-mini",
                "--runs",
                "3",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert no_network == []
    assert "needs --live" in out and "max_tokens 48" in out and "3 call(s)" in out


def test_demo_stream_more_than_five_paid_runs_needs_yes(
    no_network: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    from stratos import cli

    code = cli.main(
        ["demo", "stream", "--compare", "deepseek:deepseek-flash", "--runs", "6", "--live"]
    )
    assert code == 2 and "--yes-spend" in capsys.readouterr().out
    assert no_network == []


def test_demo_stream_with_fake_providers(
    no_network: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    from stratos import cli

    assert cli.main(["demo", "stream", "--provider", "fake:one two three"]) == 0
    out = capsys.readouterr().out
    assert " ms  " in out and "TTFT" in out and "chunks" in out
    assert (
        cli.main(
            [
                "demo",
                "stream",
                "--compare",
                "fake:abc",
                "fake:defgh",
                "deepseek:deepseek-flash",
                "--runs",
                "3",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "TTFT p50" in out and "fake:abc" in out and "fake:defgh" in out
    assert "needs --live" in out
    assert no_network == []


def test_demo_lists_stream(capsys: pytest.CaptureFixture[str]) -> None:
    from stratos import cli

    assert cli.main(["demo"]) == 0
    assert "stream" in capsys.readouterr().out


def test_live_tests_deselected_by_default() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--co",
            "-q",
            "-p",
            "no:cacheprovider",
            str(ROOT / "tests" / "live"),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "deselected" in proc.stdout, proc.stdout + proc.stderr
    assert "test_live_ping.py::" not in proc.stdout
