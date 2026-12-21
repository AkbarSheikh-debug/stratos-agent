"""Token budget for paid vendors.

Every paid call goes through BudgetLedger: before_call caps max_tokens and refuses a call
that could push this run past the budget; after_call records the vendor's own usage report
(or the estimate when there is none) as one JSON line in runs/usage.jsonl.
Prompts, images and keys are never logged.
"""

from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stratos.providers.base import PAID_VENDORS, ProviderError

DEFAULT_BUDGET = 5000
DEFAULT_MAX_TOKENS_CAP = 1024
DEFAULT_LOG = Path("runs") / "usage.jsonl"
CHARS_PER_TOKEN = 4
# Rough prompt cost of one image, corrected afterwards from the vendor's usage report.
IMAGE_TOKENS = {"low": 300, "auto": 1500}


class BudgetExceeded(ProviderError):
    """A paid call was refused before sending because it could pass the token budget."""


def estimate_tokens(chars: int) -> int:
    return math.ceil(max(chars, 0) / CHARS_PER_TOKEN)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


@dataclass
class Reservation:
    """Tokens set aside by before_call until after_call or cancel settles them."""

    vendor: str
    model: str
    paid: bool
    max_tokens: int  # capped value the adapter must send
    est_prompt_tokens: int
    reserved: int


class BudgetLedger:
    def __init__(
        self,
        budget_tokens: int | None = None,
        log_path: Path | str | None = None,
        max_tokens_cap: int | None = None,
    ) -> None:
        self.budget_tokens = (
            budget_tokens
            if budget_tokens is not None
            else _env_int("STRATOS_TOKEN_BUDGET", DEFAULT_BUDGET)
        )
        self.max_tokens_cap = (
            max_tokens_cap
            if max_tokens_cap is not None
            else _env_int("STRATOS_MAX_TOKENS_CAP", DEFAULT_MAX_TOKENS_CAP)
        )
        self.log_path = Path(log_path) if log_path is not None else DEFAULT_LOG
        self.used = 0  # tokens spent by paid calls in this run
        self.reserved = 0  # tokens held by calls in flight
        self._lock = threading.Lock()

    def before_call(
        self,
        vendor: str,
        model: str,
        est_prompt_chars: int,
        max_tokens: int,
        *,
        paid: bool | None = None,
    ) -> Reservation:
        """Cap max_tokens and reserve the worst case. Raises BudgetExceeded for paid calls
        that could pass the budget. Local vendors are never blocked or capped."""
        is_paid = vendor in PAID_VENDORS if paid is None else paid
        est = estimate_tokens(est_prompt_chars)
        if not is_paid:
            return Reservation(vendor, model, False, max_tokens, est, 0)
        capped = max(1, min(max_tokens, self.max_tokens_cap))
        need = est + capped
        with self._lock:
            if self.used + self.reserved + need > self.budget_tokens:
                raise BudgetExceeded(
                    f"token budget reached: {self.used} of {self.budget_tokens} tokens used "
                    f"this run, and this call could need about {need} more "
                    f"({vendor}:{model}). Raise it with STRATOS_TOKEN_BUDGET=<tokens>."
                )
            self.reserved += need
        return Reservation(vendor, model, True, capped, est, need)

    def cancel(self, res: Reservation) -> None:
        """Release a reservation for a call that never reached the vendor (or was refused)."""
        with self._lock:
            self.reserved = max(0, self.reserved - res.reserved)
        res.reserved = 0

    def after_call(
        self,
        res: Reservation,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        completion_chars: int = 0,
    ) -> dict[str, Any] | None:
        """Record what the call really cost. Returns the logged record (None for local calls)."""
        if not res.paid:
            return None
        estimated = prompt_tokens is None or completion_tokens is None
        p = prompt_tokens if prompt_tokens is not None else res.est_prompt_tokens
        c = (
            completion_tokens
            if completion_tokens is not None
            else estimate_tokens(completion_chars)
        )
        record: dict[str, Any] = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "vendor": res.vendor,
            "model": res.model,
            "prompt_tokens": p,
            "completion_tokens": c,
            "estimated": estimated,
        }
        with self._lock:
            self.reserved = max(0, self.reserved - res.reserved)
            self.used += p + c
            res.reserved = 0
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(record) + "\n")
        return record


_default: BudgetLedger | None = None


def default_ledger() -> BudgetLedger:
    """The process-wide ledger: one budget for the whole run."""
    global _default
    if _default is None:
        _default = BudgetLedger()
    return _default


def summarize_usage(path: Path | str = DEFAULT_LOG) -> list[dict[str, Any]]:
    """Totals per vendor/model from a usage log, sorted by vendor then model."""
    file = Path(path)
    totals: dict[tuple[str, str], dict[str, Any]] = {}
    if not file.is_file():
        return []
    for line in file.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        key = (str(rec.get("vendor", "?")), str(rec.get("model", "?")))
        row = totals.setdefault(
            key,
            {
                "vendor": key[0],
                "model": key[1],
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "estimated_calls": 0,
            },
        )
        row["calls"] += 1
        row["prompt_tokens"] += int(rec.get("prompt_tokens") or 0)
        row["completion_tokens"] += int(rec.get("completion_tokens") or 0)
        row["estimated_calls"] += 1 if rec.get("estimated") else 0
    return [totals[k] for k in sorted(totals)]
