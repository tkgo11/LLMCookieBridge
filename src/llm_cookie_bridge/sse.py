from __future__ import annotations

import asyncio
import codecs
import math
import os
import re
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass

import httpx

from ._limits import MAX_SSE_LINE_BYTES, MAX_STREAM_BYTES
from .exceptions import BridgeError, ParseError
from .redaction import redact


@dataclass(slots=True)
class SSEEvent:
    event: str = "message"
    data: str = ""
    id: str | None = None
    retry: int | None = None

    def __repr__(self) -> str:
        return (f"SSEEvent(event={redact(self.event)!r}, data={redact(self.data)!r}, "
                f"id={redact(self.id) if self.id is not None else None!r}, retry={self.retry!r})")


DEFAULT_IDLE_TIMEOUT = 30.0
IDLE_TIMEOUT_ENV = "LLM_COOKIE_BRIDGE_IDLE_TIMEOUT"
_LINE_END = re.compile(rb"[\r\n]")


def resolve_idle_timeout(value: float | None = None) -> float:
    """Resolve explicit timeout, environment fallback, then module default."""
    if value is None:
        value = os.environ.get(IDLE_TIMEOUT_ENV, DEFAULT_IDLE_TIMEOUT)
    try:
        timeout = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("idle_timeout must be a positive finite number of seconds") from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("idle_timeout must be a positive finite number of seconds")
    return timeout


class _IdleTimeoutStream(httpx.AsyncByteStream):
    """Apply the deadline to raw transport reads, before HTTPX decodes them."""

    def __init__(self, stream: httpx.AsyncByteStream, timeout: float, provider: str):
        self.stream = stream
        self.timeout = timeout
        self.provider = provider

    async def __aiter__(self) -> AsyncIterator[bytes]:
        chunks = self.stream.__aiter__()
        started = time.monotonic()
        while True:
            try:
                remaining = max(0.0, self.timeout - (time.monotonic() - started))
                chunk = await asyncio.wait_for(anext(chunks), timeout=remaining)
            except StopAsyncIteration:
                return
            except (TimeoutError, httpx.TimeoutException) as exc:
                elapsed = time.monotonic() - started
                raise BridgeError(
                    f"{self.provider} stream timed out after {elapsed:.3f} seconds waiting for data"
                ) from exc
            if chunk:
                yield chunk
                started = time.monotonic()

    async def aclose(self) -> None:
        await self.stream.aclose()


async def iter_bytes(response: httpx.Response) -> AsyncIterator[bytes]:
    """Read decoded bytes with the idle deadline applied to raw reads."""
    timeout = response.extensions.get("llm_cookie_bridge_idle_timeout")
    if timeout is None:
        timeout = resolve_idle_timeout()
    provider = response.extensions.get("llm_cookie_bridge_provider", "provider")
    original_stream = response.stream
    response.stream = _IdleTimeoutStream(original_stream, timeout, provider)
    try:
        async for chunk in response.aiter_bytes():
            yield chunk
    finally:
        response.stream = original_stream


async def iter_text(response: httpx.Response) -> AsyncIterator[str]:
    """Decode incrementally while limiting stream and individual line bytes."""
    decoder = codecs.getincrementaldecoder(response.encoding or "utf-8")(errors="replace")
    total = 0
    line_bytes = 0
    try:
        async with aclosing(iter_bytes(response)) as chunks:
            async for chunk in chunks:
                start = 0
                while start < len(chunk):
                    match = _LINE_END.search(chunk, start)
                    end = match.start() if match else len(chunk)
                    size = end - start
                    line_bytes += size
                    total += size + (end < len(chunk))
                    if total > MAX_STREAM_BYTES:
                        raise ParseError("Provider stream exceeds byte limit")
                    if line_bytes > MAX_SSE_LINE_BYTES:
                        raise ParseError("Provider stream line exceeds byte limit")
                    if end < len(chunk):
                        line_bytes = 0
                        end += 1
                    text = decoder.decode(chunk[start:end])
                    if text:
                        yield text
                    start = end
        text = decoder.decode(b"", final=True)
        if text:
            yield text
    except ParseError:
        await response.aclose()
        raise


async def iter_lines(response: httpx.Response) -> AsyncIterator[str]:
    """Read lines while resetting the idle timeout whenever data arrives."""
    buffer = ""
    pending_lf = False
    async with aclosing(iter_text(response)) as texts:
        async for text in texts:
            if pending_lf:
                text = text.removeprefix("\n")
                pending_lf = False
            buffer += text
            while True:
                lf = buffer.find("\n")
                cr = buffer.find("\r")
                positions = [pos for pos in (lf, cr) if pos >= 0]
                if not positions:
                    break
                pos = min(positions)
                line = buffer[:pos]
                pending_lf = buffer[pos] == "\r"
                buffer = buffer[pos + 1:]
                if pending_lf and buffer:
                    buffer = buffer.removeprefix("\n")
                    pending_lf = False
                yield line
    if buffer:
        yield buffer


async def iter_sse(response: httpx.Response) -> AsyncIterator[SSEEvent]:
    event = SSEEvent()
    data_seen = False
    first_line = True
    async for line in iter_lines(response):
        if first_line:
            line = line.removeprefix("\ufeff")
            first_line = False
        if line == "":
            if data_seen or event.event != "message":
                yield event
            event = SSEEvent()
            data_seen = False
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            event.event = value
        elif field == "data":
            event.data = f"{event.data}\n{value}" if data_seen else value
            data_seen = True
        elif field == "id" and "\0" not in value:
            event.id = value
        elif field == "retry":
            if value and all("0" <= char <= "9" for char in value):
                try:
                    event.retry = int(value)
                except ValueError:
                    pass
    if data_seen or event.event != "message":
        yield event
