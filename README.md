# Stratos

Stratos is a cross-platform desktop agent that you talk to and that can see your screen.
It listens to your voice, looks at your screen, plans steps with a language model of your
choice (cloud or local), and can point at, guide or carry out actions on your desktop.
It is safe by default: it starts in dry-run mode and stops when you press Esc twice.

Stratos is inspired by OpenAI Skydive and is a clean-room project built from scratch.

**Status: under construction, built stage by stage.**

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
stratos doctor
pytest
```

Copy `.env.example` to `.env` and fill in only the API keys you use.

## License

MIT
