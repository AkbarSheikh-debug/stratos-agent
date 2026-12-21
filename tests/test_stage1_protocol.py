"""Stage 1: the stratos.v1 protocol (envelope, events, media header, schema) and timing."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from stratos.protocol.envelope import (
    PROTOCOL_VERSION,
    Envelope,
    ProtocolError,
    make_envelope,
    parse_envelope,
)
from stratos.protocol.events import (
    DIRECTION,
    EVENT_MODELS,
    ActionResultEvent,
    CommandEvent,
    CompanionEvent,
    ConfirmRequestEvent,
    ConfirmResponseEvent,
    ElementsEvent,
    ErrorEvent,
    FrameEvent,
    ModeSetEvent,
    SayEvent,
    SessionCreateEvent,
    SessionReadyEvent,
    SpeechFinalEvent,
    SpeechPartialEvent,
    StopEvent,
    TaskStartEvent,
    TaskUpdateEvent,
    UIElement,
    UserInterruptEvent,
)
from stratos.protocol.media import (
    HEADER_SIZE,
    KIND_JPEG,
    KIND_PCM16,
    MediaHeader,
    pack_media,
    unpack_media,
)
from stratos.protocol.schema import build_schema, default_schema_path, export_schema, schema_text
from stratos.timing.clocks import CLOCK_NAMES, ActionTimer, RunLog
from stratos.timing.stats import percentile, summarize

SAMPLES: dict[str, BaseModel] = {
    "session.create": SessionCreateEvent(
        platform="windows",
        screen_width=2560,
        screen_height=1440,
        scale=1.5,
        capabilities=["frames", "elements", "voice", "input", "overlay", "confirm_ui"],
        target_app="notepad.exe",
        generation=3,
    ),
    "frame": FrameEvent(
        seq=7,
        width=1280,
        height=720,
        diff=0.25,
        captured_ts=1_700_000_000_000,
        sent_ts=1_700_000_000_004,
        target_app=None,
    ),
    "elements": ElementsEvent(
        seq=7,
        items=[
            UIElement(id=1, role="button", name="Save", bbox=(10, 20, 80, 24)),
            UIElement(id=2, role="edit", name="Password", bbox=(10, 60, 200, 24), secure=True),
            UIElement(
                id=3,
                role="edit",
                name="Search",
                bbox=(-5, 0, 100, 20),
                value="cats",
                enabled=False,
            ),
        ],
    ),
    "task.start": TaskStartEvent(text="open the settings", source="typed"),
    "speech.partial": SpeechPartialEvent(text="open the", stable_ms=120),
    "speech.final": SpeechFinalEvent(text="open the settings", ended_ts=1_700_000_000_500),
    "action.result": ActionResultEvent(
        action_id="a1",
        ok=False,
        error="element gone",
        posted=True,
        via="ax",
        timings={"dispatch_ms": 3.5, "app_response_ms": 41.0},
    ),
    "confirm.response": ConfirmResponseEvent(action_id="a1", approved=False),
    "user.interrupt": UserInterruptEvent(kind="esc_esc", generation=4),
    "mode.set": ModeSetEvent(mode="guide"),
    "session.ready": SessionReadyEvent(session="s1", mode="dry-run", coord_note="pixels"),
    "command": CommandEvent(
        action_id="a2",
        task_id="t1",
        generation=4,
        line='click 12 "Save"',
        op="click",
        args={"button": "left", "count": 1, "nested": {"ok": [1, 2]}},
        point=(640, 360),
        element_id=12,
        risk="low",
        mode="drive",
    ),
    "confirm.request": ConfirmRequestEvent(
        action_id="a2", line="click Delete", reason="destructive"
    ),
    "companion": CompanionEvent(state="thinking", label="Looking...", point=None),
    "say": SayEvent(text="Done."),
    "task.update": TaskUpdateEvent(task_id="t1", status="done", summary="saved the file"),
    "stop": StopEvent(reason="esc esc"),
    "error": ErrorEvent(code="bad_frame", message="seq mismatch"),
}


def _wire(event_type: str, data: dict[str, Any] | None = None, **env: Any) -> str:
    """A valid wire message for event_type, with the envelope fields overridden by env."""
    base = make_envelope(event_type, SAMPLES[event_type], session="s1").model_dump()
    if data is not None:
        base["data"] = data
    base.update(env)
    return json.dumps(base)


# --- envelope and events ---------------------------------------------------------------


def test_samples_cover_every_event() -> None:
    assert set(SAMPLES) == set(EVENT_MODELS)
    assert set(DIRECTION) == set(EVENT_MODELS)
    for event_type, sample in SAMPLES.items():
        assert type(sample) is EVENT_MODELS[event_type]


def test_directions() -> None:
    to_brain = {t for t, d in DIRECTION.items() if d == "client-to-brain"}
    to_client = {t for t, d in DIRECTION.items() if d == "brain-to-client"}
    assert to_brain == {
        "session.create",
        "frame",
        "elements",
        "task.start",
        "speech.partial",
        "speech.final",
        "action.result",
        "confirm.response",
        "user.interrupt",
        "mode.set",
    }
    assert to_client == {
        "session.ready",
        "command",
        "confirm.request",
        "companion",
        "say",
        "task.update",
        "stop",
        "error",
    }


@pytest.mark.parametrize("event_type", list(EVENT_MODELS))
def test_every_event_round_trips(event_type: str) -> None:
    sample = SAMPLES[event_type]
    envelope = make_envelope(event_type, sample, session="s1")
    assert envelope.v == PROTOCOL_VERSION
    assert re.fullmatch(r"[0-9a-f]{32}", envelope.id)
    assert envelope.ts > 1_600_000_000_000

    parsed, data = parse_envelope(envelope.model_dump_json())
    assert parsed == envelope
    assert type(data) is type(sample)
    assert data == sample

    # bytes off the socket parse the same way
    _, again = parse_envelope(envelope.model_dump_json().encode("utf-8"))
    assert again == sample


def test_envelope_ids_are_unique() -> None:
    ids = {make_envelope("say", SAMPLES["say"]).id for _ in range(50)}
    assert len(ids) == 50


def test_unknown_field_in_data_raises() -> None:
    data = SAMPLES["say"].model_dump(mode="json") | {"volume": 11}
    with pytest.raises(ProtocolError):
        parse_envelope(_wire("say", data))


def test_unknown_field_in_nested_element_raises() -> None:
    data = SAMPLES["elements"].model_dump(mode="json")
    data["items"][0]["color"] = "red"
    with pytest.raises(ProtocolError):
        parse_envelope(_wire("elements", data))


def test_unknown_field_in_envelope_raises() -> None:
    with pytest.raises(ProtocolError):
        parse_envelope(_wire("say", extra="x"))


@pytest.mark.parametrize("version", ["stratos.v2", "stratos.v0", "", None, 1])
def test_wrong_version_raises(version: object) -> None:
    with pytest.raises(ProtocolError) as info:
        parse_envelope(_wire("say", v=version))
    assert info.value.code == "bad_version"


def test_missing_version_raises() -> None:
    raw = json.loads(_wire("say"))
    del raw["v"]
    with pytest.raises(ProtocolError):
        parse_envelope(json.dumps(raw))


def test_unknown_type_raises() -> None:
    with pytest.raises(ProtocolError) as info:
        parse_envelope(_wire("say", type="teleport"))
    assert info.value.code == "unknown_type"


@pytest.mark.parametrize("text", ["not json", "[1, 2]", '"say"', "", b"\xff\xfe"])
def test_garbage_raises(text: str | bytes) -> None:
    with pytest.raises(ProtocolError):
        parse_envelope(text)


def test_make_envelope_rejects_unknown_type_and_wrong_model() -> None:
    with pytest.raises(ProtocolError):
        make_envelope("teleport", SAMPLES["say"])
    with pytest.raises(ProtocolError):
        make_envelope("stop", SAMPLES["say"])


def test_values_are_not_coerced() -> None:
    # A string must never turn into an approval.
    with pytest.raises(ProtocolError):
        parse_envelope(_wire("confirm.response", {"action_id": "a1", "approved": "yes"}))
    with pytest.raises(ProtocolError):
        parse_envelope(_wire("user.interrupt", {"kind": "pointer", "generation": "5"}))
    with pytest.raises(ProtocolError):
        parse_envelope(_wire("say", ts="1700000000000"))


def test_missing_required_field_raises() -> None:
    with pytest.raises(ProtocolError):
        parse_envelope(_wire("confirm.response", {"action_id": "a1"}))


def test_invalid_mode_and_state_raise() -> None:
    with pytest.raises(ProtocolError):
        parse_envelope(_wire("mode.set", {"mode": "yolo"}))
    with pytest.raises(ProtocolError):
        parse_envelope(_wire("companion", {"state": "dancing", "label": "", "point": None}))


def test_secure_element_cannot_carry_a_value() -> None:
    data = SAMPLES["elements"].model_dump(mode="json")
    data["items"][1]["value"] = "hunter2"
    with pytest.raises(ProtocolError):
        parse_envelope(_wire("elements", data))


def test_defaults() -> None:
    create = SessionCreateEvent(
        platform="linux",
        screen_width=800,
        screen_height=600,
        scale=1.0,
        capabilities=[],
        target_app=None,
    )
    assert create.mode == "dry-run"
    assert create.generation == 1
    assert ConfirmRequestEvent(action_id="a", line="l", reason="r").timeout_s == 20.0
    element = UIElement(id=1, role="r", name="n", bbox=(0, 0, 1, 1))
    assert element.enabled is True and element.secure is False and element.value is None


def test_command_carries_generation() -> None:
    _, data = parse_envelope(make_envelope("command", SAMPLES["command"]).model_dump_json())
    assert isinstance(data, CommandEvent)
    assert data.generation == 4
    assert data.point == (640, 360)
    payload = SAMPLES["command"].model_dump(mode="json")
    del payload["generation"]
    with pytest.raises(ProtocolError):
        parse_envelope(_wire("command", payload))


def test_user_interrupt_carries_generation() -> None:
    _, data = parse_envelope(_wire("user.interrupt"))
    assert isinstance(data, UserInterruptEvent)
    assert data.generation == 4
    with pytest.raises(ProtocolError):
        parse_envelope(_wire("user.interrupt", {"kind": "esc_esc"}))
    with pytest.raises(ProtocolError):
        parse_envelope(_wire("user.interrupt", {"kind": "esc_esc", "generation": 0}))


def test_envelope_model_is_strict() -> None:
    with pytest.raises(ValueError):
        Envelope.model_validate(
            {
                "v": "stratos.v1",
                "type": "say",
                "id": "x",
                "session": None,
                "ts": 1,
                "data": {},
                "extra": 1,
            }
        )


# --- media header ----------------------------------------------------------------------


def test_header_is_13_bytes() -> None:
    assert HEADER_SIZE == 13
    assert len(pack_media(KIND_JPEG, 1, b"")) == 13


def test_header_layout_is_big_endian() -> None:
    blob = pack_media(KIND_JPEG, 0x01020304, b"jpg", ts_ms=0x0A0B0C0D0E0F1011)
    assert blob[:13] == bytes.fromhex("01010203040a0b0c0d0e0f1011")
    assert blob[13:] == b"jpg"


@pytest.mark.parametrize("kind", [KIND_JPEG, KIND_PCM16])
def test_media_round_trip(kind: int) -> None:
    payload = bytes(range(256)) * 10
    header, body = unpack_media(pack_media(kind, 2**32 - 1, payload, ts_ms=1_700_000_000_123))
    assert header == MediaHeader(kind=kind, seq=2**32 - 1, ts_ms=1_700_000_000_123)
    assert body == payload


def test_media_ts_defaults_to_now() -> None:
    header, _ = unpack_media(pack_media(KIND_PCM16, 0, b"\x00\x00"))
    assert header.ts_ms > 1_600_000_000_000


@pytest.mark.parametrize("size", [0, 1, 12])
def test_short_blob_raises(size: int) -> None:
    with pytest.raises(ProtocolError):
        unpack_media(b"\x01" * size)


def test_unknown_kind_raises() -> None:
    blob = bytes([9]) + pack_media(KIND_JPEG, 1, b"x", ts_ms=1)[1:]
    with pytest.raises(ProtocolError):
        unpack_media(blob)
    with pytest.raises(ProtocolError):
        pack_media(9, 1, b"x")


def test_pack_rejects_out_of_range() -> None:
    with pytest.raises(ProtocolError):
        pack_media(KIND_JPEG, 2**32, b"")
    with pytest.raises(ProtocolError):
        pack_media(KIND_JPEG, -1, b"")
    with pytest.raises(ProtocolError):
        pack_media(KIND_JPEG, 0, b"", ts_ms=-1)


# --- schema ----------------------------------------------------------------------------


def test_schema_has_every_event_with_direction() -> None:
    schema = build_schema()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    defs = schema["$defs"]
    for event_type in EVENT_MODELS:
        assert defs[event_type]["x-direction"] == DIRECTION[event_type]
        assert defs[event_type]["x-event-type"] == event_type
    assert "Envelope" in defs and "UIElement" in defs
    assert len(schema["oneOf"]) == len(EVENT_MODELS)
    assert schema["x-media-header"]["size"] == 13
    assert defs["command"]["additionalProperties"] is False
    assert "generation" in defs["command"]["required"]
    # every $ref resolves inside the document
    refs = re.findall(r'"\$ref": "#/\$defs/([^"]+)"', json.dumps(schema))
    assert refs and all(ref in defs for ref in refs)


def test_export_schema_writes_file(tmp_path: Path) -> None:
    out = export_schema(tmp_path / "nested" / "schema.json")
    assert json.loads(out.read_text(encoding="utf-8")) == build_schema()


def test_committed_schema_is_current() -> None:
    path = default_schema_path()
    assert path.is_file(), "run `stratos demo schema`"
    assert path.read_text(encoding="utf-8") == schema_text(), "run `stratos demo schema`"


# --- timing ----------------------------------------------------------------------------


def test_percentile_matches_hand_computed() -> None:
    values = list(range(1, 11))
    assert percentile(values, 50) == pytest.approx(5.5)
    assert percentile(values, 95) == pytest.approx(9.55)
    assert percentile(values, 0) == 1
    assert percentile(values, 100) == 10
    assert percentile(reversed(values), 50) == pytest.approx(5.5)
    assert percentile([7.0], 95) == 7.0


def test_percentile_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1, 2], 101)


def test_summarize() -> None:
    summary = summarize(range(1, 11))
    assert summary == {"p50": 5.5, "p95": pytest.approx(9.55), "min": 1.0, "max": 10.0, "n": 10}
    assert summarize([]) == {"p50": None, "p95": None, "min": None, "max": None, "n": 0}


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_action_timer_record() -> None:
    clock = FakeClock()
    timer = ActionTimer("a1", 'click 3 "OK"', clock=clock)
    timer.mark("observation_start")
    clock.now += 0.012
    timer.mark("observation_end")
    timer.mark("inference_start")
    clock.now += 0.25
    timer.mark("inference_end")
    timer.set("transport_ms", 4.5)

    record = timer.to_record()
    assert set(record) == {"ts", "action_id", "line", *CLOCK_NAMES}
    assert record["action_id"] == "a1"
    assert record["line"] == 'click 3 "OK"'
    assert isinstance(record["ts"], int) and record["ts"] > 1_600_000_000_000
    assert record["observation_ms"] == pytest.approx(12.0)
    assert record["inference_ms"] == pytest.approx(250.0)
    assert record["transport_ms"] == 4.5
    for missing in ("dispatch_ms", "app_response_ms", "feedback_ms"):
        assert record[missing] is None


def test_action_timer_half_marked_clock_is_none() -> None:
    timer = ActionTimer("a1", clock=FakeClock())
    timer.mark("dispatch_start")
    assert timer.to_record()["dispatch_ms"] is None


def test_action_timer_rejects_unknown_names() -> None:
    timer = ActionTimer("a1")
    with pytest.raises(ValueError):
        timer.mark("lunch_start")
    with pytest.raises(ValueError):
        timer.set("lunch_ms", 1.0)


def test_action_timer_uses_perf_counter_by_default() -> None:
    timer = ActionTimer("a1")
    timer.mark("feedback_start")
    timer.mark("feedback_end")
    value = timer.to_record()["feedback_ms"]
    assert value is not None and 0.0 <= value < 1000.0


def test_runlog_writes_valid_jsonl(tmp_path: Path) -> None:
    log = RunLog(tmp_path / "runs", started=datetime(2026, 12, 21, 9, 5, 7))
    assert log.path == tmp_path / "runs" / "20261221-090507.jsonl"

    clock = FakeClock()
    for i in range(3):
        timer = ActionTimer(f"a{i}", f"line {i}", clock=clock)
        timer.mark("dispatch_start")
        clock.now += 0.001 * (i + 1)
        timer.mark("dispatch_end")
        log.write(timer.to_record())

    lines = log.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    records = [json.loads(line) for line in lines]
    assert [r["action_id"] for r in records] == ["a0", "a1", "a2"]
    assert records[2]["dispatch_ms"] == pytest.approx(3.0)
    assert records[0]["observation_ms"] is None


def test_runlog_default_name_and_nan(tmp_path: Path) -> None:
    log = RunLog(tmp_path)
    assert re.fullmatch(r"\d{8}-\d{6}\.jsonl", log.path.name)
    with pytest.raises(ValueError):
        log.write({"x": float("nan")})


# --- demo and CLI ----------------------------------------------------------------------


async def test_protocol_demo_over_loopback() -> None:
    from stratos.demos.protocol_demo import FAKE_JPEG_SIZE, run_protocol_demo

    result = await run_protocol_demo(pings=5)
    assert len(result.pings_ms) == 5
    assert result.ping_summary["n"] == 5
    assert len(result.header) == 13
    assert result.echoed_header == result.header
    assert result.header[0] == KIND_JPEG
    assert result.raw_size == FAKE_JPEG_SIZE
    assert result.base64_size == 4 * ((FAKE_JPEG_SIZE + 2) // 3)


def test_cli_demo_schema_writes_to_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from stratos import cli

    out = tmp_path / "s.json"
    assert cli.main(["demo", "schema", "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == build_schema()
    assert str(out) in capsys.readouterr().out


def test_cli_demo_without_name_lists_demos(capsys: pytest.CaptureFixture[str]) -> None:
    from stratos import cli

    assert cli.main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "protocol" in out and "schema" in out


def test_cli_unknown_demo(capsys: pytest.CaptureFixture[str]) -> None:
    from stratos import cli

    assert cli.main(["demo", "nope"]) == 2
    assert "unknown demo" in capsys.readouterr().out
