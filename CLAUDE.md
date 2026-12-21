# Stratos

Stratos (repo: stratos-agent, package: stratos) is a clean-room, cross-platform voice and screen desktop agent, inspired by OpenAI Skydive and built from scratch.

## Rules
- Python 3.11+, asyncio first, full type hints, Pydantic v2. Keep modules small.
- NO vendor LLM SDKs. Never install openai, anthropic, google-genai, ollama or similar packages. All model calls use httpx.AsyncClient with streaming.
- Two processes: the BODY (screen capture, microphone, accessibility tree, mouse and keyboard, companion overlay, kill switch, executor) and the BRAIN (model providers, planner, decision model, safety gate, session loop, MCP). They talk only through the stratos.v1 WebSocket protocol.
- Safe by default: mode "dry-run" is the default everywhere. "drive" mode needs the --allow-drive flag. Esc pressed twice within 1.0 s stops everything. A confirm request with no answer counts as NO. Hard-block safety rules can never be turned off by config. MCP clients can never approve a confirm request and can never switch on drive mode.
- The body owns the "generation" number. It goes up whenever the user takes over (Esc Esc, mouse or keyboard touch). The body drops every command whose generation is not the current one.
- Our own overlay (companion ring, HUD) must never appear in frames we send to a model.
- Every OS-specific feature sits behind an abstract base class with a Fake/Recording implementation. OS libraries (pynput, mss, pywinauto, pyobjc, pyatspi, sounddevice, faster_whisper) are imported lazily inside functions, so importing stratos never fails on a machine without a display.
- Tests never move the real mouse, never press real keys, never open real windows, never call real model APIs.
- Small API budget: the user pays per token and has a limited key. Real calls to paid vendors (openai, anthropic, gemini, openrouter, deepseek) happen ONLY when the command is given --live (for pytest: STRATOS_LIVE=1 plus -m live). Every such call goes through providers/budget.py, which (a) caps max_tokens, (b) refuses to send a request that would push the run past the token budget (input estimated as characters/4 before sending, then corrected from the vendor's own usage report), and (c) appends one JSON line per call to runs/usage.jsonl. Live checks send text only (an image only with --vision, one tiny image), use max_tokens <= 64, temperature 0, no retries and at most 3 calls. Local vendors (ollama, lmstudio, vllm) are free and are not capped.
- Never print or log API key values, only variable names. Never read the value of password or secure text fields.
- Each stage adds tests/test_stageN_<name>.py and a `stratos demo <name>` command. Never break tests from earlier stages. Run the whole suite before finishing.

## Layout
```
src/stratos/
  protocol/   envelope.py, events.py, media.py, schema.py      (Stage 1)
  timing/     clocks.py, stats.py, replay.py                   (Stage 1, replay in Stage 11)
  providers/  base.py, sse.py, ndjson.py, openai_compat.py, anthropic.py, gemini.py, ollama.py, fake.py, registry.py, keys.py, budget.py   (Stage 2)
  vision/     gate.py, capture.py, mask.py, elements.py, coords.py, ax/ (base.py, fake.py, windows.py, macos.py, linux.py)   (Stage 3)
  cognition/  dsl.py, stream_parser.py, prompts.py, planner.py (Stage 4), decider.py (Stage 5), pointer.py (Stage 10)
  safety/     killswitch.py, rules.py, injection.py, gate.py, audit.py   (Stage 6)
  body/       input_backend.py, watchers.py, executor.py, fixture_app.py (Stage 7), overlay.py, client.py (Stage 9)
  voice/      mic.py, endpoint.py, stt.py, speculative.py, instant.py   (Stage 8)
  brain/      session.py, loop.py, server.py, hud.html          (Stage 9)
  mcp/        server.py, tools.py                               (Stage 11)
  config.py (Stage 10), bench.py (Stage 11), cli.py
```

## Names that never change
- Protocol version string: "stratos.v1". WebSocket paths: /v1/session (body), /v1/hud (HUD page), /v1/control (MCP). Default address ws://127.0.0.1:8765.
- Modes: "dry-run", "guide", "background", "drive".
- Companion states: "idle", "listening", "thinking", "acting", "confirming", "paused", "done", "error".
- Provider strings are "vendor:model", vendors: openai, anthropic, gemini, openrouter, deepseek, ollama, lmstudio, vllm, openai-compatible, fake.
- Coordinate spaces: "pixels" (screenshot pixels) and "norm1000" (0..1000 on both axes).
- Key classes: Envelope, UIElement, ProviderSpec, Provider, ChangeGate, ElementTable, CoordinateMapper, Command, LineStreamParser, Planner, Decider, KillSwitch, SafetyGate, Verdict, RepeatGuard, Executor, InputBackend, AccessibilityBackend, Endpointer, InstantRouter, SpeculativeTurn, BrainServer, BodyClient, Session, ActionTimer.
- The six timing clocks: observation_ms, transport_ms, inference_ms, dispatch_ms, app_response_ms, feedback_ms. Logged as JSONL under runs/.

## Stages
0 setup, 1 protocol and timing, 2 providers, 3 vision, 4 planner and stream parser, 5 decision model, 6 safety, 7 executor, 8 voice, 9 brain server and body client, 10 local models, 11 MCP, replay, bench, release.
