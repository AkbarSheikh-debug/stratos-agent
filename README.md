# Stratos

Stratos is a cross-platform desktop agent that you talk to and that can see your screen.
It listens to your voice, looks at your screen, plans steps with a language model of your
choice (cloud or local), and can point at, guide or carry out actions on your desktop.
It is safe by default: it starts in dry-run mode and stops when you press Esc twice.

Stratos is inspired by OpenAI Skydive and is a clean-room project built from scratch.

**Status: under construction, built stage by stage.**

The exact Claude Code prompt for each finished stage, and the commands used to test it,
are in [docs/PROMPTS.md](docs/PROMPTS.md).

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
stratos doctor
pytest
```

Copy `.env.example` to `.env` and fill in only the API keys you use.

## Model providers

Providers are named `vendor:model`, for example `deepseek:deepseek-flash` or
`ollama:qwen3-vl:8b`. All calls are plain streaming HTTP (httpx), with no vendor SDKs.

```bash
stratos ping deepseek:deepseek-flash            # dry run: shows what would be sent, no call
stratos ping deepseek:deepseek-flash --live     # exactly one call, max_tokens 16
stratos ping deepseek:deepseek-flash --vision --live
stratos demo stream --provider ollama:qwen3-vl:8b
stratos demo stream --compare ollama:qwen3-vl:8b deepseek:deepseek-flash --runs 3 --live
stratos usage                                   # token totals from runs/usage.jsonl
```

Paid vendors (openai, anthropic, gemini, openrouter, deepseek) are only called with `--live`,
and every paid call goes through a token budget (`STRATOS_TOKEN_BUDGET`, default 5000 per
run; `STRATOS_MAX_TOKENS_CAP`, default 1024). Each call is logged to `runs/usage.jsonl`
without prompts or keys. Local vendors (ollama, lmstudio, vllm) are free and uncapped.
Other variables: `OLLAMA_HOST`, `OPENAI_COMPAT_BASE_URL`, `OPENAI_COMPAT_API_KEY`.

Live tests are deselected by default: `STRATOS_LIVE=1 pytest -m live tests/live`.

## License

MIT
