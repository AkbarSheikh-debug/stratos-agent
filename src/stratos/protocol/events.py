"""Event payloads of the stratos.v1 protocol: one Pydantic model per event type.

Every model forbids unknown fields and validates strictly, so a peer cannot slip in
``"approved": "yes"`` or ``"generation": "3"`` and have it coerced. Tuple fields
(``bbox``, ``point``) accept JSON arrays, but their items are still strict ints.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Mode = Literal["dry-run", "guide", "background", "drive"]
CompanionState = Literal[
    "idle", "listening", "thinking", "acting", "confirming", "paused", "done", "error"
]
Capability = Literal["frames", "elements", "voice", "input", "ax_actions", "overlay", "confirm_ui"]
Direction = Literal["client-to-brain", "brain-to-client"]

CLIENT_TO_BRAIN: Direction = "client-to-brain"
BRAIN_TO_CLIENT: Direction = "brain-to-client"


class Event(BaseModel):
    """Base for every payload: strict, and unknown fields are an error."""

    model_config = ConfigDict(extra="forbid", strict=True)


class UIElement(Event):
    """One accessibility element. ``bbox`` is (x, y, w, h) in screenshot pixels."""

    id: int
    role: str
    name: str
    bbox: tuple[int, int, int, int] = Field(strict=False)
    enabled: bool = True
    value: str | None = None
    secure: bool = False

    @model_validator(mode="after")
    def _secure_fields_carry_no_value(self) -> UIElement:
        # The body must never read a password or secure text field, so it can never send one.
        if self.secure and self.value is not None:
            raise ValueError("a secure element must not carry a value")
        return self


# --- client to brain -------------------------------------------------------------------


class SessionCreateEvent(Event):
    platform: Literal["macos", "windows", "linux"]
    screen_width: int = Field(gt=0)
    screen_height: int = Field(gt=0)
    scale: float = Field(gt=0)
    capabilities: list[Capability]
    mode: Mode = "dry-run"
    target_app: str | None
    generation: int = Field(default=1, ge=1)


class FrameEvent(Event):
    """Announces a screenshot; the JPEG follows as a binary frame with the same seq."""

    seq: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    diff: float = Field(ge=0.0, le=1.0)
    captured_ts: int
    sent_ts: int
    target_app: str | None


class ElementsEvent(Event):
    seq: int = Field(ge=0)
    items: list[UIElement]


class TaskStartEvent(Event):
    text: str
    source: Literal["typed", "voice", "mcp"]


class SpeechPartialEvent(Event):
    text: str
    stable_ms: int = Field(ge=0)


class SpeechFinalEvent(Event):
    text: str
    ended_ts: int


class ActionResultEvent(Event):
    action_id: str
    ok: bool
    error: str | None
    posted: bool
    via: str | None
    timings: dict[str, float]


class ConfirmResponseEvent(Event):
    action_id: str
    approved: bool


class UserInterruptEvent(Event):
    kind: Literal["esc_esc", "pointer", "keyboard"]
    generation: int = Field(ge=1, description="The NEW generation, after the bump.")


class ModeSetEvent(Event):
    mode: Mode


# --- brain to client -------------------------------------------------------------------


class SessionReadyEvent(Event):
    session: str
    mode: Mode
    coord_note: str


class CommandEvent(Event):
    action_id: str
    task_id: str
    generation: int = Field(ge=1)
    line: str
    op: str
    args: dict[str, Any]
    point: tuple[int, int] | None = Field(strict=False, description="Screenshot pixels.")
    element_id: int | None
    risk: str
    mode: Mode


class ConfirmRequestEvent(Event):
    action_id: str
    line: str
    reason: str
    timeout_s: float = Field(default=20.0, gt=0)


class CompanionEvent(Event):
    state: CompanionState
    label: str
    point: tuple[int, int] | None = Field(strict=False)


class SayEvent(Event):
    text: str


class TaskUpdateEvent(Event):
    task_id: str
    status: Literal["running", "done", "failed", "stopped"]
    summary: str


class StopEvent(Event):
    reason: str


class ErrorEvent(Event):
    code: str
    message: str


EVENT_MODELS: dict[str, type[BaseModel]] = {
    "session.create": SessionCreateEvent,
    "frame": FrameEvent,
    "elements": ElementsEvent,
    "task.start": TaskStartEvent,
    "speech.partial": SpeechPartialEvent,
    "speech.final": SpeechFinalEvent,
    "action.result": ActionResultEvent,
    "confirm.response": ConfirmResponseEvent,
    "user.interrupt": UserInterruptEvent,
    "mode.set": ModeSetEvent,
    "session.ready": SessionReadyEvent,
    "command": CommandEvent,
    "confirm.request": ConfirmRequestEvent,
    "companion": CompanionEvent,
    "say": SayEvent,
    "task.update": TaskUpdateEvent,
    "stop": StopEvent,
    "error": ErrorEvent,
}

_CLIENT_EVENTS = (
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
)

DIRECTION: dict[str, Direction] = {
    name: (CLIENT_TO_BRAIN if name in _CLIENT_EVENTS else BRAIN_TO_CLIENT) for name in EVENT_MODELS
}
