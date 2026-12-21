"""Live smoke tests: ONE real ping call per paid vendor (max_tokens 16).

Deselected by default (pyproject addopts: -m 'not live'). To run:
    STRATOS_LIVE=1 pytest -m live tests/live
Each test also skips unless its vendor's key is set (in the environment or ./.env).
Override a model with STRATOS_LIVE_MODEL_<VENDOR>, for example STRATOS_LIVE_MODEL_DEEPSEEK.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from stratos.demos.ping import make_plan, run_ping
from stratos.providers.base import VENDOR_TABLE
from stratos.providers.keys import load_env_file

ROOT = Path(__file__).resolve().parents[2]

LIVE_MODELS = {
    "openai": "gpt-5-nano",
    "anthropic": "claude-haiku-5-5",
    "gemini": "gemini-2.5-flash-lite",
    "openrouter": "openai/gpt-5-nano",
    "deepseek": "deepseek-flash",
}


@pytest.mark.live
@pytest.mark.parametrize("vendor", sorted(LIVE_MODELS))
async def test_live_ping(vendor: str) -> None:
    if os.environ.get("STRATOS_LIVE") != "1":
        pytest.skip("set STRATOS_LIVE=1 to run live tests")
    load_env_file(ROOT / ".env")
    key_env = VENDOR_TABLE[vendor][1]
    assert key_env is not None
    if not os.environ.get(key_env):
        pytest.skip(f"{key_env} is not set")
    model = os.environ.get(f"STRATOS_LIVE_MODEL_{vendor.upper()}", LIVE_MODELS[vendor])
    plan = make_plan(f"{vendor}:{model}")
    assert plan.max_tokens == 16
    result = await run_ping(plan)  # exactly one call, through the budget ledger
    assert result.reply, result.reason
