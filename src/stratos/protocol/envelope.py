"""The stratos.v1 text envelope that wraps every JSON event on the WebSocket."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from stratos.protocol.events import EVENT_MODELS

PROTOCOL_VERSION: Literal["stratos.v1"] = "stratos.v1"


class ProtocolError(ValueError):
    """A message that does not follow stratos.v1. ``code`` is short and machine-readable."""

    def __init__(self, message: str, code: str = "invalid") -> None:
        super().__init__(message)
        self.code = code


class Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    v: Literal["stratos.v1"]
    type: str
    id: str
    session: str | None
    ts: int
    data: dict[str, Any]


def now_ms() -> int:
    """Wall-clock milliseconds since the Unix epoch."""
    return time.time_ns() // 1_000_000


def make_envelope(type: str, data_model: BaseModel, session: str | None = None) -> Envelope:
    """Wrap an event payload. The payload's class must be the one registered for ``type``."""
    model = EVENT_MODELS.get(type)
    if model is None:
        raise ProtocolError(f"unknown event type {type!r}", code="unknown_type")
    if not isinstance(data_model, model):
        raise ProtocolError(
            f"event {type!r} needs {model.__name__}, got {data_model.__class__.__name__}",
            code="wrong_model",
        )
    return Envelope(
        v=PROTOCOL_VERSION,
        type=type,
        id=uuid.uuid4().hex,
        session=session,
        ts=now_ms(),
        data=data_model.model_dump(mode="json"),
    )


def parse_envelope(text: str | bytes) -> tuple[Envelope, BaseModel]:
    """Parse one JSON message into its envelope and typed payload, or raise ProtocolError."""
    try:
        raw = json.loads(text)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ProtocolError(f"message is not valid JSON: {exc}", code="bad_json") from exc
    if not isinstance(raw, dict):
        raise ProtocolError("message must be a JSON object", code="bad_json")

    version = raw.get("v")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(
            f"unsupported protocol version {version!r}, expected {PROTOCOL_VERSION!r}",
            code="bad_version",
        )

    try:
        envelope = Envelope.model_validate(raw)
    except ValidationError as exc:
        raise ProtocolError(f"invalid envelope: {exc}", code="invalid") from exc

    model = EVENT_MODELS.get(envelope.type)
    if model is None:
        raise ProtocolError(f"unknown event type {envelope.type!r}", code="unknown_type")

    try:
        data = model.model_validate(envelope.data)
    except ValidationError as exc:
        raise ProtocolError(f"invalid {envelope.type!r} data: {exc}", code="invalid") from exc
    return envelope, data
