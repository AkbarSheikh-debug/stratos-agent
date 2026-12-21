"""Stage 0: the package installs, imports and the doctor command runs."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

PACKAGES = [
    "stratos",
    "stratos.protocol",
    "stratos.timing",
    "stratos.providers",
    "stratos.vision",
    "stratos.vision.ax",
    "stratos.cognition",
    "stratos.safety",
    "stratos.body",
    "stratos.voice",
    "stratos.brain",
    "stratos.mcp",
    "stratos.cli",
]

KEY_NAMES = [
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
]


def _env_without_keys() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in KEY_NAMES}
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def test_import_stratos() -> None:
    import stratos

    assert stratos.__version__ == "0.0.1"


@pytest.mark.parametrize("name", PACKAGES)
def test_every_package_imports(name: str) -> None:
    importlib.import_module(name)


def test_package_folders_have_init() -> None:
    src = ROOT / "src" / "stratos"
    for name in PACKAGES[1:-1]:
        folder = src.joinpath(*name.split(".")[1:])
        assert (folder / "__init__.py").is_file(), folder


def test_doctor_runs_without_keys() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "stratos.cli", "doctor"],
        env=_env_without_keys(),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    for name in KEY_NAMES:
        assert name in proc.stdout
    assert "Python" in proc.stdout


def test_doctor_never_prints_key_values(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from stratos import cli

    secret = "sk-test-SHOULD-NOT-APPEAR-123"
    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    monkeypatch.setattr(cli, "_ollama_status", lambda: "skipped in test")
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "DEEPSEEK_API_KEY" in out
    assert secret not in out


@pytest.mark.parametrize("name", ["brain", "body", "run", "demo", "replay", "bench", "mcp"])
def test_pending_commands_say_coming(name: str, capsys: pytest.CaptureFixture[str]) -> None:
    from stratos import cli

    assert cli.main([name]) == 0
    assert "coming in Stage" in capsys.readouterr().out


def test_live_tests_are_deselected_by_default(tmp_path: Path) -> None:
    probe = tmp_path / "test_probe.py"
    probe.write_text(
        "import pytest\n\n"
        "@pytest.mark.live\n"
        "def test_paid_call():\n"
        "    raise AssertionError('live test must not run')\n\n"
        "def test_normal():\n"
        "    pass\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(ROOT / "pyproject.toml"),
            "--rootdir",
            str(tmp_path),
            "-p",
            "no:cacheprovider",
            str(probe),
        ],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "1 passed" in proc.stdout
    assert "1 deselected" in proc.stdout


@pytest.mark.live
def test_live_marker_placeholder() -> None:
    """Never runs in a plain `pytest`; real live checks arrive in Stage 2."""
    if os.environ.get("STRATOS_LIVE") != "1":
        pytest.skip("set STRATOS_LIVE=1 to run live tests")
