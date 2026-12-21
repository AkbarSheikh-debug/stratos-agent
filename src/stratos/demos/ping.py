"""`stratos ping P [--vision] [--live]`: a one-call smoke test of a provider."""

from __future__ import annotations

import argparse
import asyncio
import io
import os
from dataclasses import dataclass, field

import httpx

from stratos.providers.base import ImageDetail, ProviderError, ProviderSpec, StreamMetrics
from stratos.providers.budget import (
    CHARS_PER_TOKEN,
    IMAGE_TOKENS,
    BudgetExceeded,
    BudgetLedger,
    default_ledger,
    estimate_tokens,
)
from stratos.providers.keys import MissingKeyError

TEXT_SYSTEM = "Reply with one word."
TEXT_PROMPT = "Say: ok"
VISION_PROMPT = "What color is the square? One word."


@dataclass
class PingPlan:
    spec: ProviderSpec
    system: str
    prompt: str
    max_tokens: int
    images: list[bytes] = field(default_factory=list)
    image_detail: ImageDetail = "auto"
    expect: str | None = None  # the reply must contain this (lower case)

    @property
    def est_prompt_tokens(self) -> int:
        chars = len(self.system) + len(self.prompt)
        chars += len(self.images) * IMAGE_TOKENS[self.image_detail] * CHARS_PER_TOKEN
        return estimate_tokens(chars)


@dataclass
class PingResult:
    ok: bool
    reason: str
    reply: str = ""
    metrics: StreamMetrics | None = None


def square_jpeg(width: int = 256, height: int = 144) -> bytes:
    """A white JPEG with one red square in the middle."""
    from PIL import Image, ImageDraw  # lazy

    img = Image.new("RGB", (width, height), "white")
    side = height // 2
    left, top = (width - side) // 2, (height - side) // 2
    ImageDraw.Draw(img).rectangle([left, top, left + side, top + side], fill=(220, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def make_plan(spec_string: str, vision: bool = False) -> PingPlan:
    spec = ProviderSpec.parse(spec_string)
    if vision:
        return PingPlan(spec, TEXT_SYSTEM, VISION_PROMPT, 8, [square_jpeg()], "low", "red")
    return PingPlan(spec, TEXT_SYSTEM, TEXT_PROMPT, 16)


def _reason(err: ProviderError) -> str:
    if isinstance(err, MissingKeyError):
        return f"missing key: {err.message}"
    if isinstance(err, BudgetExceeded):
        return f"budget: {err.message}"
    if err.status == 401:
        return f"401 unauthorized: {err.message}"
    if err.status == 404:
        return f"404 unknown model: {err.message}"
    if err.status == 429:
        return f"429 rate limited: {err.message}"
    if err.message == "timeout":
        return "timeout"
    if err.message == "empty reply":
        return "empty reply"
    return str(err)


async def run_ping(
    plan: PingPlan,
    *,
    client: httpx.AsyncClient | None = None,
    ledger: BudgetLedger | None = None,
) -> PingResult:
    """Make exactly one call (temperature 0, reasoning off) and judge the reply."""
    from stratos.providers.base import Provider
    from stratos.providers.registry import make_provider

    provider: Provider | None = None
    try:
        provider = make_provider(plan.spec, client=client, ledger=ledger)
        reply = await provider.complete(
            plan.system,
            plan.prompt,
            images=plan.images,
            max_tokens=plan.max_tokens,
            temperature=0.0,
            reasoning="off",
            image_detail=plan.image_detail,
        )
    except ProviderError as err:
        metrics = provider.last_metrics if provider is not None else None
        return PingResult(False, _reason(err), metrics=metrics)
    reply = reply.strip()
    if plan.expect and plan.expect not in reply.lower():
        return PingResult(
            False, f"reply does not contain {plan.expect!r}", reply, provider.last_metrics
        )
    return PingResult(True, "ok", reply, provider.last_metrics)


def _fmt_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f} ms"


def print_plan(plan: PingPlan, ledger: BudgetLedger) -> None:
    spec = plan.spec
    key = spec.key_env or "(none needed)"
    key_state = (
        "" if not spec.key_env else (" is set" if os.environ.get(spec.key_env) else " is NOT set")
    )
    est = plan.est_prompt_tokens
    print(f"ping {spec} (dry run, nothing sent)")
    print(f"  vendor      {spec.vendor}")
    print(f"  model       {spec.model}")
    print(f"  max_tokens  {plan.max_tokens}")
    images = f", {len(plan.images)} image (detail {plan.image_detail})" if plan.images else ""
    print(
        f"  estimate    ~{est} prompt + {plan.max_tokens} completion = ~{est + plan.max_tokens}"
        f" tokens{images}"
    )
    print(f"  key         {key}{key_state}")
    print(f"  budget      {ledger.used} of {ledger.budget_tokens} tokens used this run")
    print("Add --live to send exactly one call.")


def print_result(plan: PingPlan, result: PingResult, ledger: BudgetLedger) -> None:
    m = result.metrics
    print(f"ping {plan.spec}")
    print(f"  reply       {result.reply!r}")
    print(f"  ttft        {_fmt_ms(m.ttft_ms if m else None)}")
    print(f"  total       {_fmt_ms(m.total_ms if m else None)}")
    if m is not None and (m.prompt_tokens is not None or m.completion_tokens is not None):
        print(
            f"  tokens      {m.prompt_tokens} prompt + {m.completion_tokens} completion"
            " (vendor report)"
        )
    else:
        print("  tokens      not reported by the vendor")
    if plan.spec.paid:
        print(f"  budget      {ledger.used} of {ledger.budget_tokens} tokens used this run")
    print("PASS" if result.ok else f"FAIL: {result.reason}")


def cmd_ping(args: argparse.Namespace) -> int:
    try:
        plan = make_plan(args.provider, vision=args.vision)
    except ValueError as exc:
        print(f"stratos ping: {exc}")
        return 2
    ledger = default_ledger()
    if plan.spec.paid and not args.live:
        print_plan(plan, ledger)
        return 0
    result = asyncio.run(run_ping(plan, ledger=ledger))
    print_result(plan, result, ledger)
    return 0 if result.ok else 1
