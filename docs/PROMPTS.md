# Stratos: the Claude Code prompts, stage by stage

Stratos was built by pasting one prompt per stage into Claude Code. This file has the exact
prompts used so far, and the terminal commands run after each stage to test it.
It covers only the stages that are built (Stage 0 to Stage 2). New stages are added here as
they are finished.

How to use it:

- **Follow along from scratch:** for each stage, paste the prompt into Claude Code, then run
  that stage's terminal commands.
- **Already cloned this repo?** Skip the setup lines at the top of Stage 0's terminal block
  (`mkdir`, `git init`, `gh repo create`). Create the virtual environment, run
  `pip install -e ".[dev]"`, and start from any stage's checks.
- **Paid API calls:** commands with `--live` make real calls to a paid vendor and use a few
  tokens from your key. Every other command is free and makes no paid network calls. Put your
  key in `.env` (copy `.env.example`), never in a file you commit.
- **Local model:** `ollama pull qwen3-vl:8b` needs [Ollama](https://ollama.com) installed.
  Stage 2 works without it; the local rows simply show a connection error.

---

## Stage 0: Setup and the rule book (CLAUDE.md)

### Prompt: Stage 0
_project rules, skeleton, doctor_

````text
You are setting up a new Python project called Stratos (repo: stratos-agent, package: stratos). Stratos is a clean-room, cross-platform voice and screen desktop agent, inspired by OpenAI Skydive and built from scratch.

Create these files:

1. CLAUDE.md with exactly these sections and rules:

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

2. pyproject.toml (hatchling, src layout). Project name stratos-agent, version 0.0.1, requires-python >=3.11. Dependencies: httpx, websockets>=13, pydantic>=2.7, numpy, pillow, mss, pynput, rich. Optional extras: voice = [sounddevice, faster-whisper]; windows = [pywinauto]; macos = [pyobjc-framework-ApplicationServices, pyobjc-framework-Quartz, pyobjc-framework-Cocoa]; dev = [pytest, pytest-asyncio, ruff, mypy]. Script: stratos = "stratos.cli:main". pytest config: asyncio_mode = "auto", testpaths = ["tests"], markers = ["live: calls a real paid API, only runs with STRATOS_LIVE=1"], addopts = "-m 'not live'".

3. All package folders from the layout with __init__.py files (empty modules are fine for later stages).

4. src/stratos/cli.py using argparse with subcommands: doctor, brain, body, run, demo, replay, bench, mcp. Only doctor works now; the rest print "coming in Stage N". `stratos doctor` prints: Python version, OS name, screen size if mss works (else "no display"), which of OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, DEEPSEEK_API_KEY are set (names only, never values), and whether Ollama answers at http://127.0.0.1:11434/api/tags within 1 second (list model names if it does). Use rich for a clean table.

5. .gitignore (.venv, __pycache__, runs/, .env, *.egg-info), .env.example listing the five key names with empty values, LICENSE (MIT), and a short README.md that says what Stratos is, says it is inspired by OpenAI Skydive and built from scratch, and says "under construction, built stage by stage".

6. tests/test_stage0_setup.py: checks that `import stratos` works, every package folder imports, and `stratos doctor` runs without error with no keys set, and a test function marked @pytest.mark.live is deselected by a plain `pytest` run.

Then run: pip install -e ".[dev]" and pytest. Fix anything that fails. Show me the final tree.
````

### Terminal (after Claude Code finishes)

```bash
mkdir stratos-agent && cd stratos-agent
git init -b main
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
claude                           # paste the Stage 0 prompt

pytest -v
stratos doctor
git add . && git commit -m "Stage 0: project rules, skeleton and doctor"
gh repo create stratos-agent --public --source . --push
```

---

## Stage 1: Two processes and the wire between them

### Prompt: Stage 1
_stratos.v1 protocol, binary frames, generations, six clocks_

````text
Implement Stage 1: the stratos.v1 protocol and the timing clocks. Follow CLAUDE.md exactly.

1. src/stratos/protocol/envelope.py
- Envelope (Pydantic v2, extra="forbid"): v: Literal["stratos.v1"], type: str, id: str (uuid4 hex), session: str | None, ts: int (ms since epoch), data: dict.
- make_envelope(type, data_model, session) and parse_envelope(text) -> (Envelope, typed data model). parse_envelope validates data against the model registered for that type and raises ProtocolError on unknown type, wrong version, or unknown fields.

2. src/stratos/protocol/events.py: one Pydantic model per event (all extra="forbid"), plus EVENT_MODELS: dict[str, type[BaseModel]] and a DIRECTION dict ("client-to-brain" or "brain-to-client").
Shared: Mode = Literal["dry-run","guide","background","drive"]. CompanionState = Literal["idle","listening","thinking","acting","confirming","paused","done","error"].
UIElement: id: int, role: str, name: str, bbox: tuple[int,int,int,int] (x, y, w, h in screenshot pixels), enabled: bool = True, value: str | None = None, secure: bool = False.
Client to brain:
- session.create: platform Literal["macos","windows","linux"], screen_width, screen_height, scale: float, capabilities: list[str] (any of "frames","elements","voice","input","ax_actions","overlay","confirm_ui"), mode: Mode = "dry-run", target_app: str | None, generation: int = 1
- frame: seq, width, height, diff: float, captured_ts, sent_ts, target_app: str | None (the JPEG follows as a binary frame with the same seq)
- elements: seq, items: list[UIElement]
- task.start: text, source: Literal["typed","voice","mcp"]
- speech.partial: text, stable_ms: int
- speech.final: text, ended_ts: int
- action.result: action_id, ok: bool, error: str | None, posted: bool, via: str | None, timings: dict[str, float]
- confirm.response: action_id, approved: bool
- user.interrupt: kind: Literal["esc_esc","pointer","keyboard"], generation: int (the NEW generation after the bump)
- mode.set: mode: Mode
Brain to client:
- session.ready: session, mode, coord_note: str
- command: action_id, task_id, generation: int, line: str, op: str, args: dict, point: tuple[int,int] | None (screenshot pixels), element_id: int | None, risk: str, mode: Mode
- confirm.request: action_id, line, reason, timeout_s: float = 20.0
- companion: state: CompanionState, label: str, point: tuple[int,int] | None
- say: text
- task.update: task_id, status: Literal["running","done","failed","stopped"], summary: str
- stop: reason
- error: code, message

3. src/stratos/protocol/media.py: the 13-byte header, struct format ">BIQ" (kind uint8, seq uint32, ts_ms uint64). KIND_JPEG = 1, KIND_PCM16 = 2. pack_media / unpack_media. Reject blobs shorter than 13 bytes and unknown kinds with ProtocolError.

4. src/stratos/protocol/schema.py: export_schema() writes protocol/stratos-protocol.v1.json (JSON Schema 2020-12) at the repo root, with $defs for every event and x-direction on each. Add `stratos demo schema` to regenerate it.

5. src/stratos/timing/clocks.py: ActionTimer with mark(name) using time.perf_counter, and to_record() returning the six clocks (observation_ms, transport_ms, inference_ms, dispatch_ms, app_response_ms, feedback_ms; missing ones are None) plus action_id, line and a wall-clock ts. RunLog writes one JSON object per line to runs/<YYYYmmdd-HHMMSS>.jsonl.
   src/stratos/timing/stats.py: percentile(values, p) with linear interpolation, and summarize(values) -> {p50, p95, min, max, n}.

6. `stratos demo protocol`: start a websockets server on 127.0.0.1 on a free port, connect a client, do session.create -> session.ready, send a frame event plus a fake 40 KB JPEG as a binary frame, have the server echo the header back, and print a rich table: round-trip ms for 20 pings with p50/p95, the 13 header bytes in hex, and the size of the same image as base64 vs raw bytes.

7. tests/test_stage1_protocol.py: round-trip every event type through make_envelope/parse_envelope; unknown field, wrong version and unknown type all raise ProtocolError; the header is exactly 13 bytes and round-trips; a short blob raises; command and user.interrupt carry generation; percentile matches hand-computed values for [1..10] at p50 and p95; RunLog writes valid JSONL to a tmp dir. Run the full suite.
````

### Terminal (after Claude Code finishes)

```bash
pytest -v
stratos demo protocol
git add . && git commit -m "Stage 1: stratos.v1 protocol, binary frames, generations, six clocks" && git push
```

---

## Stage 2: Talking to any model without an SDK

### Prompt: Stage 2
_streaming adapters with no SDKs, TTFT metrics_

````text
Implement Stage 2: streaming model providers with no SDKs. Follow CLAUDE.md exactly (httpx only).

1. src/stratos/providers/base.py
- ProviderSpec: parse("vendor:model") -> vendor, model, base_url, key_env, coord_space. Split on the FIRST colon only, so "ollama:qwen3-vl:8b" gives model "qwen3-vl:8b". Unknown vendor raises ValueError listing valid vendors.
- Default coord_space: "pixels" for anthropic, openai, deepseek, openrouter, lmstudio, vllm, openai-compatible; "norm1000" for gemini and for any ollama model whose name contains "qwen" or "holo". Overridable from config later.
- Provider (ABC): async stream_text(system: str, prompt: str, images: list[bytes] = [], max_tokens: int = 512, temperature: float = 0.0, reasoning: Literal["off","low","default"] = "default") -> AsyncIterator[str]; async warm() -> None; last_metrics: StreamMetrics (request_start, ttft_ms, total_ms, chunks, chars, prompt_tokens, completion_tokens; the two token counts are None if the vendor did not report them).
- reasoning: some models think silently before they answer, and that hidden thinking costs time and eats the max_tokens budget. Each adapter maps "off" and "low" to that vendor's own setting for thinking or reasoning effort when the vendor has one (for example a reasoning-effort field, or a thinking on/off switch) and sends nothing extra for vendors that have none. Keep each mapping in one small dict at the top of the adapter, so it is easy to correct against the vendor's current docs. Later stages use "off" for the decider and the pointer, and "low" for the planner.
- ProviderError with status code and a short message. Never include key values in errors or logs. If a stream finishes with no text at all, raise ProviderError("empty reply") instead of returning an empty string, so callers use their fallback.
- No automatic retry once a stream has started (retrying would repeat commands). One retry is allowed only for connection errors before the first byte.
- Usage: every adapter fills prompt_tokens and completion_tokens from the vendor's own usage report. OpenAI-style streams: send stream_options {"include_usage": true} for openai, deepseek and openrouter only, and read `usage` from the last chunk before [DONE]. Anthropic: usage in message_start and message_delta. Gemini: usageMetadata. Ollama: prompt_eval_count and eval_count in the done object. stream_text also takes image_detail: Literal["low","auto"] = "auto"; "low" is sent as "detail":"low" inside image_url for openai and deepseek only (DeepSeek shrinks a low-detail image to 512x512) and is ignored elsewhere.

2. src/stratos/providers/sse.py: sse_data(response): collect "data:" lines, a blank line ends an event, ignore comment lines starting with ":" and id:/retry: lines, and expose the event name (needed for Anthropic).
   src/stratos/providers/ndjson.py: ndjson_objects(response).

3. Adapters, each sharing one httpx.AsyncClient (timeout connect=5 s, read=60 s):
- openai_compat.py: POST {base}/chat/completions with stream=true. Images as {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}}. Base URLs: openai https://api.openai.com/v1, openrouter https://openrouter.ai/api/v1, deepseek https://api.deepseek.com, lmstudio http://127.0.0.1:1234/v1, vllm http://127.0.0.1:8000/v1, openai-compatible from config or OPENAI_COMPAT_BASE_URL. Text from choices[0].delta.content, stop at [DONE].
- anthropic.py: POST https://api.anthropic.com/v1/messages, headers x-api-key and anthropic-version: 2023-06-01, stream=true, system as a top-level field, images as {"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":...}}. Text from content_block_delta events where delta.type == "text_delta". Raise ProviderError on an "error" event.
- gemini.py: POST https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse with header x-goog-api-key, systemInstruction, contents parts [{text}, {inline_data:{mime_type:"image/jpeg", data}}], generationConfig {maxOutputTokens, temperature}. Text from candidates[0].content.parts[*].text.
- ollama.py: native POST {OLLAMA_HOST or http://127.0.0.1:11434}/api/chat with stream=true, messages with "images": [base64...], options {temperature, num_predict}, keep_alive "10m". NDJSON; text from message.content; stop at done=true. warm() sends a 1-token request so the model is loaded.
- fake.py: FakeProvider(script: str, chunk_sizes: list[int] | "random", delay_ms: float, ttft_ms: float) that streams a fixed script in pieces. Used by all later tests.
- registry.py: make_provider(spec_string) -> Provider. keys.py: read_key(vendor) from env (OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, DEEPSEEK_API_KEY); local vendors need no key; a missing key raises a clear error naming the variable.

4. src/stratos/providers/budget.py and the live check.
   - BudgetLedger(budget_tokens from env STRATOS_TOKEN_BUDGET, default 5000; log_path runs/usage.jsonl). before_call(vendor, model, est_prompt_chars, max_tokens) raises BudgetExceeded (a ProviderError subclass with a plain message: how many tokens used, the budget, and how to raise it) when used + estimate + max_tokens would pass the budget; it does nothing for local vendors. after_call(...) records the real usage from the vendor (or the estimate if none) as one JSON line: time, vendor, model, prompt_tokens, completion_tokens, estimated yes/no. Never log prompts, images or keys. Every paid adapter calls both hooks, so no code path can skip the ledger.
   - `stratos usage` prints the totals per vendor/model from runs/usage.jsonl.
   - `stratos ping P [--vision] [--live]`: a smoke test of one provider. Without --live it prints exactly what it would send (vendor, model, max_tokens 16, the estimated tokens) and exits without any network call to paid vendors; local vendors run straight away. With --live it makes ONE call: system "Reply with one word.", prompt "Say: ok", max_tokens 16, temperature 0, reasoning "off". It prints the reply, TTFT, total time, tokens used (from the vendor's usage report), the running total against the budget, and PASS or FAIL with the reason (missing key, 401, 404 unknown model, 429, timeout, empty reply). With --vision it sends one generated 256x144 JPEG (a white background with one red square) and asks "What color is the square? One word.", max_tokens 8, image_detail "low", and PASS only if the reply contains "red".
5. `stratos demo stream --provider P [--prompt TEXT] [--image path.png]`: print each chunk as it arrives with its time offset in ms, then TTFT, total time and chunk count. `stratos demo stream --compare P1 P2 ... [--image path] --runs 3` prints a rich table with TTFT p50/p95 and total p50 per provider (use timing.stats). For paid vendors this demo needs --live, defaults to max_tokens 48 and runs 3 (more than 5 needs --yes-spend); without --live it prints what it would send and runs only the local vendors.

6. tests/test_stage2_providers.py using httpx.MockTransport (no network):
- For OpenAI-style, Anthropic, Gemini and Ollama: feed realistic recorded bodies and check the joined text.
- Split the same body into 1-byte, 7-byte and random-size pieces (use an async byte stream) and check the joined text is identical every time.
- "ollama:qwen3-vl:8b" parses to model "qwen3-vl:8b" and coord_space "norm1000"; "anthropic:claude-haiku-5-5" gives "pixels".
- A missing key error names the env variable and never contains a key value. HTTP 401 becomes ProviderError with status 401.
- ttft_ms is measured and is less than total_ms.
- reasoning="off" reaches the request body in the shape each adapter documents (check with MockTransport), and a stream with no text raises ProviderError("empty reply").
- Each adapter reads the vendor's usage report out of a recorded body (OpenAI-style with and without the usage chunk, Anthropic, Gemini, Ollama), including when the body is cut into 1-byte pieces. A DeepSeek-style stream that has keep-alive comment lines (": keep-alive"), reasoning_content deltas (which must never appear in the returned text) and a final usage chunk before [DONE] returns only the answer text. Text arriving after [DONE] is ignored. A multi-byte character (for example 世) split across two packets decodes correctly.
- Budget: a call that would pass the budget raises BudgetExceeded BEFORE any request is made (assert the MockTransport saw zero requests); local vendors are never blocked; the log line has no prompt text and no key; `stratos ping deepseek:deepseek-flash` without --live makes zero requests.
- tests/live/test_live_ping.py: one test per paid vendor, marked @pytest.mark.live and skipped unless STRATOS_LIVE=1 and that vendor's key is set; each makes exactly one ping call (max_tokens 16) and asserts a non-empty reply. Show with `pytest --co -q` that they are deselected by default.
Run the full suite (the live tests must not run).
````

### Terminal (after Claude Code finishes)

```bash
pytest -v
ollama pull qwen3-vl:8b
# 1. free, no network to paid vendors: shows what would be sent
stratos ping deepseek:deepseek-flash
# 2. ONE real call, about 30 tokens
stratos ping deepseek:deepseek-flash --live
stratos usage
# 3. optional, one tiny image
stratos ping deepseek:deepseek-flash --vision --live
# 4. the timing demo, 3 short runs
stratos demo stream --compare deepseek:deepseek-flash ollama:qwen3-vl:8b --prompt "Count from 1 to 10" --runs 3 --live
git add . && git commit -m "Stage 2: zero-SDK streaming adapters with TTFT metrics" && git push
```

