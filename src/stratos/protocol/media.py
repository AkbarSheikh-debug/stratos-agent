"""Binary media frames: a 13-byte big-endian header followed by the payload.

Header layout (struct ">BIQ"): kind uint8, seq uint32, ts_ms uint64.
"""

from __future__ import annotations

import struct
from typing import NamedTuple

from stratos.protocol.envelope import ProtocolError, now_ms

HEADER = struct.Struct(">BIQ")
HEADER_SIZE = HEADER.size  # 13

KIND_JPEG = 1
KIND_PCM16 = 2
KINDS: frozenset[int] = frozenset({KIND_JPEG, KIND_PCM16})

_MAX_SEQ = 2**32 - 1
_MAX_TS = 2**64 - 1


class MediaHeader(NamedTuple):
    kind: int
    seq: int
    ts_ms: int


def pack_media(kind: int, seq: int, payload: bytes, ts_ms: int | None = None) -> bytes:
    """Prefix ``payload`` with the media header. ``ts_ms`` defaults to now."""
    if kind not in KINDS:
        raise ProtocolError(f"unknown media kind {kind}", code="bad_media")
    if not 0 <= seq <= _MAX_SEQ:
        raise ProtocolError(f"media seq {seq} does not fit in uint32", code="bad_media")
    ts = now_ms() if ts_ms is None else ts_ms
    if not 0 <= ts <= _MAX_TS:
        raise ProtocolError(f"media ts_ms {ts} does not fit in uint64", code="bad_media")
    return HEADER.pack(kind, seq, ts) + payload


def unpack_media(blob: bytes) -> tuple[MediaHeader, bytes]:
    """Split a binary frame into its header and payload, or raise ProtocolError."""
    if len(blob) < HEADER_SIZE:
        raise ProtocolError(
            f"media blob is {len(blob)} bytes, shorter than the {HEADER_SIZE}-byte header",
            code="bad_media",
        )
    header = MediaHeader(*HEADER.unpack_from(blob))
    if header.kind not in KINDS:
        raise ProtocolError(f"unknown media kind {header.kind}", code="bad_media")
    return header, bytes(blob[HEADER_SIZE:])
