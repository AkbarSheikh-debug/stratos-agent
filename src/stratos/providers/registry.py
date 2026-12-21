"""make_provider("vendor:model") -> Provider."""

from __future__ import annotations

import httpx

from stratos.providers.base import Provider, ProviderSpec
from stratos.providers.budget import BudgetLedger
from stratos.providers.keys import read_key


def make_provider(
    spec_string: str | ProviderSpec,
    *,
    client: httpx.AsyncClient | None = None,
    ledger: BudgetLedger | None = None,
) -> Provider:
    """Build the adapter for a spec. Raises ValueError for an unknown vendor and
    MissingKeyError (naming the env variable) when a paid vendor has no key."""
    spec = spec_string if isinstance(spec_string, ProviderSpec) else ProviderSpec.parse(spec_string)
    vendor = spec.vendor
    if vendor == "fake":
        from stratos.providers.fake import FakeProvider

        return FakeProvider(script=spec.model, model=spec.model)
    key = read_key(vendor)
    if vendor == "anthropic":
        from stratos.providers.anthropic import AnthropicProvider

        return AnthropicProvider(spec, key=key, client=client, ledger=ledger)
    if vendor == "gemini":
        from stratos.providers.gemini import GeminiProvider

        return GeminiProvider(spec, key=key, client=client, ledger=ledger)
    if vendor == "ollama":
        from stratos.providers.ollama import OllamaProvider

        return OllamaProvider(spec, key=key, client=client, ledger=ledger)
    from stratos.providers.openai_compat import OpenAICompatProvider

    return OpenAICompatProvider(spec, key=key, client=client, ledger=ledger)
