"""Command-line entry point for Stratos."""

from __future__ import annotations

import argparse
import os
import platform
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

KEY_NAMES: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
)

OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"

# Subcommands that are not built yet, and the stage that brings them.
PENDING: dict[str, int] = {
    "brain": 9,
    "body": 9,
    "run": 9,
    "replay": 11,
    "bench": 11,
    "mcp": 11,
}


def _screen_rows() -> list[tuple[str, str]]:
    """Screen size in OS units, screenshot size in pixels and the scale between them."""
    from stratos.vision.capture import describe_screen

    info = describe_screen()
    if info is None:
        return [("Screen", "no display")]
    return [
        ("Screen (OS units)", f"{info.screen_w}x{info.screen_h}"),
        ("Screenshot (pixels)", f"{info.shot_w}x{info.shot_h}"),
        ("Scale", f"{info.scale:.2f}"),
    ]


def _accessibility_status() -> str:
    from rich.markup import escape

    from stratos.vision.ax import NullAccessibility, make_accessibility

    backend = make_accessibility()
    if isinstance(backend, NullAccessibility):
        return f"[dim]none[/dim] ({escape(backend.reason)})"
    return f"[green]{escape(backend.name)}[/green]"


def _ollama_status() -> str:
    """Ask the local Ollama server for its models, waiting at most 1 second."""
    import httpx

    try:
        resp = httpx.get(OLLAMA_TAGS_URL, timeout=1.0)
        resp.raise_for_status()
        models = [str(m.get("name", "?")) for m in resp.json().get("models", [])]
    except (httpx.HTTPError, ValueError, AttributeError):
        return "not reachable"
    if not models:
        return "running, no models"
    return "running: " + ", ".join(models)


def cmd_doctor(_args: argparse.Namespace) -> int:
    from stratos.body.startup import start_body

    start_body()  # before any capture library, so sizes come out in physical pixels
    from rich.console import Console
    from rich.table import Table

    table = Table(title="stratos doctor", show_header=True, header_style="bold")
    table.add_column("Check")
    table.add_column("Result")

    table.add_row("Python", platform.python_version())
    table.add_row("OS", f"{platform.system()} {platform.release()}")
    for check, result in _screen_rows():
        table.add_row(check, result)
    table.add_row("Accessibility", _accessibility_status())
    for name in KEY_NAMES:
        # Only the variable name is ever shown, never the value.
        state = "[green]set[/green]" if os.environ.get(name) else "[dim]not set[/dim]"
        table.add_row(name, state)
    table.add_row("Ollama", _ollama_status())

    Console().print(table)
    return 0


def _demo_protocol(_args: argparse.Namespace) -> int:
    from stratos.demos.protocol_demo import main as run_demo

    return run_demo()


def _demo_stream(args: argparse.Namespace) -> int:
    from stratos.demos.stream_demo import cmd_stream

    _load_dotenv()
    return cmd_stream(args)


def _demo_schema(args: argparse.Namespace) -> int:
    from stratos.protocol.schema import export_schema

    out = Path(args.out) if args.out else None
    print(f"wrote {export_schema(out)}")
    return 0


def _demo_eyes(args: argparse.Namespace) -> int:
    from stratos.body.startup import start_body

    start_body()  # first, before mss, pywinauto or pynput are imported
    from stratos.demos.eyes_demo import cmd_eyes

    return cmd_eyes(args)


DemoFunc = Callable[[argparse.Namespace], int]
DEMOS: dict[str, DemoFunc] = {
    "eyes": _demo_eyes,
    "protocol": _demo_protocol,
    "schema": _demo_schema,
    "stream": _demo_stream,
}


def cmd_demo(args: argparse.Namespace) -> int:
    available = ", ".join(DEMOS)
    if args.name is None:
        print(f"stratos demo <name>: available: {available}. More demos coming in Stage 4 on.")
        return 0
    func = DEMOS.get(args.name)
    if func is None:
        print(f"stratos demo: unknown demo {args.name!r}. Available: {available}.")
        return 2
    return func(args)


def _load_dotenv() -> None:
    """Load keys from ./.env (never overriding the environment). Values are never printed."""
    from stratos.providers.keys import load_env_file

    load_env_file(Path.cwd() / ".env")


def cmd_ping(args: argparse.Namespace) -> int:
    from stratos.demos.ping import cmd_ping as run

    _load_dotenv()
    return run(args)


def cmd_usage(args: argparse.Namespace) -> int:
    from rich.console import Console
    from rich.table import Table

    from stratos.providers.budget import DEFAULT_LOG, summarize_usage

    path = Path(args.log) if args.log else DEFAULT_LOG
    rows = summarize_usage(path)
    if not rows:
        print(f"no usage recorded yet ({path})")
        return 0
    table = Table(title=f"token usage ({path})")
    for col in ("Vendor", "Model", "Calls", "Prompt", "Completion", "Total", "Estimated calls"):
        table.add_column(col)
    grand = 0
    for r in rows:
        total = r["prompt_tokens"] + r["completion_tokens"]
        grand += total
        table.add_row(
            r["vendor"],
            r["model"],
            str(r["calls"]),
            str(r["prompt_tokens"]),
            str(r["completion_tokens"]),
            str(total),
            str(r["estimated_calls"]),
        )
    Console().print(table)
    print(f"total: {grand} tokens")
    return 0


def _pending(name: str, stage: int) -> int:
    print(f"stratos {name}: coming in Stage {stage}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stratos", description="Stratos voice and screen desktop agent."
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    doctor = sub.add_parser("doctor", help="check the local environment")
    doctor.set_defaults(func=cmd_doctor)

    demo = sub.add_parser("demo", help="run a stage demo (eyes, protocol, schema, stream)")
    demo.add_argument("name", nargs="?", help="demo to run: " + ", ".join(DEMOS))
    demo.add_argument("--out", help="schema demo: write the schema here instead")
    demo.add_argument("--provider", help="stream demo: provider as vendor:model")
    demo.add_argument("--compare", nargs="+", metavar="P", help="stream demo: compare providers")
    demo.add_argument("--prompt", help="stream demo: prompt text")
    demo.add_argument("--image", help="stream demo: image file to send")
    demo.add_argument("--runs", type=int, default=3, help="stream demo: runs per provider")
    demo.add_argument("--max-tokens", type=int, default=None, help="stream demo: max_tokens")
    demo.add_argument("--live", action="store_true", help="allow calls to paid vendors")
    demo.add_argument("--yes-spend", action="store_true", help="allow more than 5 paid runs")
    demo.add_argument("--seconds", type=float, default=15.0, help="eyes demo: how long to watch")
    demo.add_argument("--target-app", help="eyes demo: app or window to read elements from")
    demo.add_argument("--threshold", type=float, default=2.5, help="eyes demo: gate threshold")
    demo.set_defaults(func=cmd_demo)

    ping = sub.add_parser("ping", help="smoke-test one provider (paid calls need --live)")
    ping.add_argument("provider", help="vendor:model, for example deepseek:deepseek-flash")
    ping.add_argument("--vision", action="store_true", help="send one tiny test image")
    ping.add_argument("--live", action="store_true", help="really call a paid vendor (one call)")
    ping.set_defaults(func=cmd_ping)

    usage = sub.add_parser("usage", help="token totals per vendor/model from runs/usage.jsonl")
    usage.add_argument("--log", help="read this usage log instead")
    usage.set_defaults(func=cmd_usage)

    for name, stage in PENDING.items():
        p = sub.add_parser(name, help=f"coming in Stage {stage}")
        p.add_argument("rest", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
        p.set_defaults(func=lambda _a, n=name, s=stage: _pending(n, s))

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 0
    result: int = func(args)
    return result


if __name__ == "__main__":
    sys.exit(main())
