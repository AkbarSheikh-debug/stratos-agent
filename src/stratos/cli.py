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


def _screen_size() -> str:
    """Return the primary screen size, or "no display" if mss cannot see one."""
    try:
        import mss  # lazy: must not break import on a headless machine

        factory = getattr(mss, "MSS", None) or mss.mss  # mss>=10 renamed the class
        with factory() as sct:
            monitors = sct.monitors
            if len(monitors) < 2:
                return "no display"
            primary = monitors[1]
            return f"{primary['width']}x{primary['height']}"
    except Exception:  # noqa: BLE001 - any failure (no lib, no display, driver error) means no screen
        return "no display"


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
    from rich.console import Console
    from rich.table import Table

    table = Table(title="stratos doctor", show_header=True, header_style="bold")
    table.add_column("Check")
    table.add_column("Result")

    table.add_row("Python", platform.python_version())
    table.add_row("OS", f"{platform.system()} {platform.release()}")
    table.add_row("Screen", _screen_size())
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


def _demo_schema(args: argparse.Namespace) -> int:
    from stratos.protocol.schema import export_schema

    out = Path(args.out) if args.out else None
    print(f"wrote {export_schema(out)}")
    return 0


DemoFunc = Callable[[argparse.Namespace], int]
DEMOS: dict[str, DemoFunc] = {
    "protocol": _demo_protocol,
    "schema": _demo_schema,
}


def cmd_demo(args: argparse.Namespace) -> int:
    available = ", ".join(DEMOS)
    if args.name is None:
        print(f"stratos demo <name>: available: {available}. More demos coming in Stage 2 on.")
        return 0
    func = DEMOS.get(args.name)
    if func is None:
        print(f"stratos demo: unknown demo {args.name!r}. Available: {available}.")
        return 2
    return func(args)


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

    demo = sub.add_parser("demo", help="run a stage demo (protocol, schema)")
    demo.add_argument("name", nargs="?", help="demo to run: " + ", ".join(DEMOS))
    demo.add_argument("--out", help="schema demo: write the schema here instead")
    demo.set_defaults(func=cmd_demo)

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
