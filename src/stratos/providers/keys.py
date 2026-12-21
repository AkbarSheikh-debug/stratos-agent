"""API keys come from environment variables. Only variable names are ever printed."""

from __future__ import annotations

import os
from pathlib import Path

from stratos.providers.base import LOCAL_VENDORS, VENDOR_TABLE, ProviderError


class MissingKeyError(ProviderError):
    """The env variable for a paid vendor is not set. The message names the variable."""


def key_env(vendor: str) -> str | None:
    if vendor not in VENDOR_TABLE:
        raise ValueError(f"unknown vendor {vendor!r}")
    return VENDOR_TABLE[vendor][1]


def read_key(vendor: str) -> str | None:
    """Return the key for a vendor, None for local vendors (and an unset openai-compatible key).

    Raises MissingKeyError naming the variable when a paid vendor has no key.
    """
    name = key_env(vendor)
    if vendor in LOCAL_VENDORS or vendor == "fake" or name is None:
        return None
    value = os.environ.get(name, "").strip()
    if value:
        return value
    if vendor == "openai-compatible":
        return None  # many self-hosted servers need no key
    raise MissingKeyError(f"{name} is not set; add it to your environment or to .env")


def load_env_file(path: Path | str = ".env") -> list[str]:
    """Load KEY=VALUE lines into os.environ without overriding variables already set.

    Returns the names loaded (never the values). A missing file is not an error.
    """
    file = Path(path)
    if not file.is_file():
        return []
    loaded: list[str] = []
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.removeprefix("export ").strip()
        value = value.strip().strip("'\"")
        if name and value and name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded
