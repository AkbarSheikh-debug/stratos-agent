"""`stratos demo protocol`: a loopback stratos.v1 session over a real WebSocket."""

from __future__ import annotations

import asyncio
import base64
import random
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from stratos.protocol.envelope import ProtocolError, make_envelope, now_ms, parse_envelope
from stratos.protocol.events import (
    ErrorEvent,
    FrameEvent,
    SessionCreateEvent,
    SessionReadyEvent,
)
from stratos.protocol.media import HEADER_SIZE, KIND_JPEG, pack_media, unpack_media
from stratos.timing.stats import Summary, summarize

if TYPE_CHECKING:
    from websockets.asyncio.server import ServerConnection

FAKE_JPEG_SIZE = 40 * 1024
COORD_NOTE = "point is (x, y) in screenshot pixels of the last frame; bbox is (x, y, w, h)"


@dataclass(frozen=True)
class ProtocolDemoResult:
    port: int
    handshake_ms: float
    pings_ms: list[float]
    ping_summary: Summary
    header: bytes
    echoed_header: bytes
    raw_size: int
    base64_size: int


def fake_jpeg(size: int = FAKE_JPEG_SIZE) -> bytes:
    """Bytes shaped like a JPEG (SOI ... EOI) with deterministic filler."""
    filler = random.Random(1).randbytes(size - 4)
    return b"\xff\xd8" + filler + b"\xff\xd9"


async def _serve_session(ws: ServerConnection) -> None:
    """Minimal brain side: answer session.create, echo the header of each media frame."""
    session_id = uuid.uuid4().hex
    announced: set[int] = set()
    async for message in ws:
        if isinstance(message, bytes):
            header, _payload = unpack_media(message)
            if header.seq not in announced:
                error = ErrorEvent(code="unannounced_frame", message=f"seq {header.seq}")
                await ws.send(make_envelope("error", error, session_id).model_dump_json())
                continue
            await ws.send(message[:HEADER_SIZE])
            continue
        _envelope, data = parse_envelope(message)
        if isinstance(data, SessionCreateEvent):
            ready = SessionReadyEvent(session=session_id, mode=data.mode, coord_note=COORD_NOTE)
            await ws.send(make_envelope("session.ready", ready, session_id).model_dump_json())
        elif isinstance(data, FrameEvent):
            announced.add(data.seq)


async def run_protocol_demo(pings: int = 20) -> ProtocolDemoResult:
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    async with serve(_serve_session, "127.0.0.1", 0) as server:
        port = int(next(iter(server.sockets)).getsockname()[1])
        async with connect(f"ws://127.0.0.1:{port}/v1/session") as ws:
            create = SessionCreateEvent(
                platform="windows",
                screen_width=1920,
                screen_height=1080,
                scale=1.0,
                capabilities=["frames", "elements"],
                target_app=None,
            )
            t0 = time.perf_counter()
            await ws.send(make_envelope("session.create", create).model_dump_json())
            envelope, ready = parse_envelope(await ws.recv())
            handshake_ms = (time.perf_counter() - t0) * 1000.0
            if not isinstance(ready, SessionReadyEvent):
                raise ProtocolError(f"expected session.ready, got {envelope.type!r}")

            jpeg = fake_jpeg()
            captured = now_ms()
            frame = FrameEvent(
                seq=1,
                width=1920,
                height=1080,
                diff=0.12,
                captured_ts=captured,
                sent_ts=now_ms(),
                target_app=None,
            )
            await ws.send(make_envelope("frame", frame, ready.session).model_dump_json())
            blob = pack_media(KIND_JPEG, frame.seq, jpeg, ts_ms=captured)
            await ws.send(blob)
            echoed = await ws.recv()
            if not isinstance(echoed, bytes):
                raise ProtocolError(f"expected the echoed header, got text: {echoed[:200]}")

            rtts: list[float] = []
            for _ in range(pings):
                start = time.perf_counter()
                pong = await ws.ping()
                await pong
                rtts.append((time.perf_counter() - start) * 1000.0)

    return ProtocolDemoResult(
        port=port,
        handshake_ms=handshake_ms,
        pings_ms=rtts,
        ping_summary=summarize(rtts),
        header=blob[:HEADER_SIZE],
        echoed_header=echoed,
        raw_size=len(jpeg),
        base64_size=len(base64.b64encode(jpeg)),
    )


def _hex_header(header: bytes) -> str:
    kind, seq, ts = header[:1], header[1:5], header[5:13]
    return " | ".join(part.hex() for part in (kind, seq, ts))


def print_protocol_demo(result: ProtocolDemoResult) -> None:
    from rich.console import Console
    from rich.table import Table

    s = result.ping_summary
    table = Table(title=f"stratos demo protocol (ws://127.0.0.1:{result.port}/v1/session)")
    table.add_column("Measure", no_wrap=True)
    table.add_column("Value", justify="right", no_wrap=True)
    table.add_row("session.create -> session.ready", f"{result.handshake_ms:.2f} ms")
    table.add_row(f"ping RTT p50 (n={s['n']})", f"{s['p50'] or 0.0:.3f} ms")
    table.add_row(f"ping RTT p95 (n={s['n']})", f"{s['p95'] or 0.0:.3f} ms")
    table.add_row("ping min / max", f"{s['min'] or 0.0:.3f} / {s['max'] or 0.0:.3f} ms")
    table.add_row("header kind | seq | ts_ms", _hex_header(result.header))
    echo_ok = result.echoed_header == result.header
    table.add_row(
        "header echoed back", "[green]match[/green]" if echo_ok else "[red]MISMATCH[/red]"
    )
    table.add_row("image as raw binary", f"{result.raw_size:,} bytes")
    overhead = (result.base64_size / result.raw_size - 1.0) * 100.0
    table.add_row("same image as base64", f"{result.base64_size:,} bytes (+{overhead:.1f}%)")
    Console().print(table)


def main() -> int:
    result = asyncio.run(run_protocol_demo())
    print_protocol_demo(result)
    return 0 if result.echoed_header == result.header else 1
