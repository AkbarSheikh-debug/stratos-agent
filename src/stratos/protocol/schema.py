"""Export the stratos.v1 protocol as one JSON Schema (draft 2020-12) document."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel
from pydantic.json_schema import models_json_schema

from stratos.protocol.envelope import PROTOCOL_VERSION, Envelope
from stratos.protocol.events import DIRECTION, EVENT_MODELS
from stratos.protocol.media import HEADER, HEADER_SIZE, KIND_JPEG, KIND_PCM16

SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
SCHEMA_FILENAME = "stratos-protocol.v1.json"


def repo_root() -> Path:
    """The source checkout this module lives in, or the current folder if installed."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


def default_schema_path() -> Path:
    return repo_root() / "protocol" / SCHEMA_FILENAME


def build_schema() -> dict[str, Any]:
    """Return the schema: $defs holds the Envelope, shared models and one entry per event."""
    models: list[tuple[type[BaseModel], Literal["validation"]]] = [(Envelope, "validation")]
    models += [(m, "validation") for m in EVENT_MODELS.values()]
    _, top = models_json_schema(models, ref_template="#/$defs/{model}")
    defs: dict[str, Any] = top["$defs"]

    # Event payloads are keyed by their wire type ("session.create"), not their class name.
    for event_type, model in EVENT_MODELS.items():
        entry = defs.pop(model.__name__)
        entry["x-event-type"] = event_type
        entry["x-direction"] = DIRECTION[event_type]
        defs[event_type] = entry

    messages = [
        {
            "allOf": [{"$ref": "#/$defs/Envelope"}],
            "properties": {
                "type": {"const": event_type},
                "data": {"$ref": f"#/$defs/{event_type}"},
            },
        }
        for event_type in EVENT_MODELS
    ]
    return {
        "$schema": SCHEMA_DIALECT,
        "$id": f"urn:stratos:protocol:{PROTOCOL_VERSION}",
        "title": PROTOCOL_VERSION,
        "description": (
            "Text messages of the stratos.v1 WebSocket protocol between body and brain. "
            "Binary frames carry media behind the header described in x-media-header."
        ),
        "oneOf": messages,
        "x-media-header": {
            "struct": HEADER.format,
            "size": HEADER_SIZE,
            "fields": ["kind:uint8", "seq:uint32", "ts_ms:uint64"],
            "kinds": {"jpeg": KIND_JPEG, "pcm16": KIND_PCM16},
        },
        "$defs": defs,
    }


def schema_text() -> str:
    return json.dumps(build_schema(), indent=2, ensure_ascii=False) + "\n"


def export_schema(path: Path | None = None) -> Path:
    """Write the schema file (default: protocol/stratos-protocol.v1.json at the repo root)."""
    target = path or default_schema_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(schema_text(), encoding="utf-8", newline="\n")
    return target
