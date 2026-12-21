"""`stratos demo stream`: watch a provider stream, or compare several on TTFT."""

from __future__ import annotations

import argparse
import asyncio
import io
import time
from collections.abc import Sequence
from pathlib import Path

from stratos.providers.base import ProviderError, ProviderSpec
from stratos.providers.budget import (
    CHARS_PER_TOKEN,
    IMAGE_TOKENS,
    BudgetLedger,
    default_ledger,
    estimate_tokens,
)
from stratos.timing.stats import summarize

SYSTEM = "Reply briefly."
DEFAULT_PROMPT = "Count from 1 to 10, separated by spaces."
PAID_MAX_TOKENS = 48
LOCAL_MAX_TOKENS = 256
MAX_RUNS_WITHOUT_YES = 5


def load_jpeg(path: Path) -> bytes:
    """Read any image Pillow understands and re-encode it as JPEG (adapters send image/jpeg)."""
    from PIL import Image  # lazy

    with Image.open(path) as img:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _max_tokens(args: argparse.Namespace, spec: ProviderSpec) -> int:
    if args.max_tokens is not None:
        return int(args.max_tokens)
    return PAID_MAX_TOKENS if spec.paid else LOCAL_MAX_TOKENS


def _plan_line(spec: ProviderSpec, prompt: str, images: int, max_tokens: int, runs: int) -> str:
    est = estimate_tokens(
        len(SYSTEM) + len(prompt) + images * IMAGE_TOKENS["auto"] * CHARS_PER_TOKEN
    )
    per_call = est + max_tokens
    return (
        f"  {spec}: would send {runs} call(s), max_tokens {max_tokens}, "
        f"~{per_call} tokens each, ~{per_call * runs} in all (needs --live)"
    )


async def _stream_once(
    spec: ProviderSpec, prompt: str, images: list[bytes], max_tokens: int, ledger: BudgetLedger
) -> int:
    from stratos.providers.registry import make_provider

    provider = make_provider(spec, ledger=ledger)
    print(f"streaming from {spec} (max_tokens {max_tokens})")
    t0 = time.perf_counter()
    async for piece in provider.stream_text(SYSTEM, prompt, images, max_tokens=max_tokens):
        print(f"  +{(time.perf_counter() - t0) * 1000:8.1f} ms  {piece!r}", flush=True)
    m = provider.last_metrics
    print(f"TTFT {m.ttft_ms or 0:.1f} ms, total {m.total_ms or 0:.1f} ms, {m.chunks} chunks")
    if m.prompt_tokens is not None or m.completion_tokens is not None:
        print(f"tokens: {m.prompt_tokens} prompt + {m.completion_tokens} completion")
    if spec.paid:
        print(f"budget: {ledger.used} of {ledger.budget_tokens} tokens used this run")
    return 0


async def _compare(
    specs: Sequence[ProviderSpec],
    prompt: str,
    images: list[bytes],
    args: argparse.Namespace,
    ledger: BudgetLedger,
) -> int:
    from rich.console import Console
    from rich.table import Table

    from stratos.providers.registry import make_provider

    table = Table(title=f"stream compare ({args.runs} runs each)")
    for col in ("Provider", "OK runs", "TTFT p50", "TTFT p95", "Total p50", "Error"):
        table.add_column(col)
    for spec in specs:
        ttfts: list[float] = []
        totals: list[float] = []
        error = ""
        try:
            provider = make_provider(spec, ledger=ledger)
            for _ in range(args.runs):
                await provider.complete(SYSTEM, prompt, images, max_tokens=_max_tokens(args, spec))
                m = provider.last_metrics
                ttfts.append(m.ttft_ms or 0.0)
                totals.append(m.total_ms or 0.0)
        except ProviderError as err:
            error = str(err)  # stop this provider on the first error: no paid retries
        t, tot = summarize(ttfts), summarize(totals)

        def ms(v: float | None) -> str:
            return "-" if v is None else f"{v:.0f} ms"

        table.add_row(str(spec), str(len(ttfts)), ms(t["p50"]), ms(t["p95"]), ms(tot["p50"]), error)
    Console().print(table)
    if any(s.paid for s in specs):
        print(f"budget: {ledger.used} of {ledger.budget_tokens} tokens used this run")
    return 0


def cmd_stream(args: argparse.Namespace) -> int:
    names: list[str] = list(args.compare or ([args.provider] if args.provider else []))
    if not names:
        print("stratos demo stream: give --provider P or --compare P1 P2 ...")
        return 2
    try:
        specs = [ProviderSpec.parse(n) for n in names]
    except ValueError as exc:
        print(f"stratos demo stream: {exc}")
        return 2
    prompt = args.prompt or DEFAULT_PROMPT
    images = [load_jpeg(Path(args.image))] if args.image else []
    runs = args.runs if args.compare else 1
    if runs < 1:
        print("stratos demo stream: --runs must be at least 1")
        return 2
    paid = [s for s in specs if s.paid]
    if paid and args.live and runs > MAX_RUNS_WITHOUT_YES and not args.yes_spend:
        print(
            f"stratos demo stream: more than {MAX_RUNS_WITHOUT_YES} runs on a paid vendor "
            "needs --yes-spend"
        )
        return 2
    if paid and not args.live:
        print("Paid vendors are not called without --live:")
        for s in paid:
            print(_plan_line(s, prompt, len(images), _max_tokens(args, s), runs))
        specs = [s for s in specs if not s.paid]
        if not specs:
            return 0
    ledger = default_ledger()
    try:
        if args.compare:
            return asyncio.run(_compare(specs, prompt, images, args, ledger))
        return asyncio.run(
            _stream_once(specs[0], prompt, images, _max_tokens(args, specs[0]), ledger)
        )
    except ProviderError as err:
        print(f"FAIL: {err}")
        return 1
