from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from .exceptions import BridgeError


@dataclass(slots=True)
class SSEEvent:
    event: str = "message"
    data: str = ""
    id: str | None = None
    retry: int | None = None


async def iter_lines(response: httpx.Response) -> AsyncIterator[str]:
    """Read lines with the configured idle timeout, including custom transports."""
    try:
        timeout = response.request.extensions.get("timeout", {}).get("read", 30.0)
    except RuntimeError:  # Standalone responses need not have an associated request.
        timeout = 30.0
    provider = response.extensions.get("llm_cookie_bridge_provider", "provider")
    lines = response.aiter_lines().__aiter__()
    while True:
        started = time.monotonic()
        try:
            line = await asyncio.wait_for(anext(lines), timeout=timeout)
        except StopAsyncIteration:
            return
        except (TimeoutError, httpx.TimeoutException) as exc:
            elapsed = time.monotonic() - started
            raise BridgeError(f"{provider} stream timed out after {elapsed:.3f} seconds waiting for data") from exc
        yield line


async def iter_sse(response: httpx.Response) -> AsyncIterator[SSEEvent]:
    event = SSEEvent()
    async for line in iter_lines(response):
        if line == "":
            if event.data or event.event != "message":
                yield event
            event = SSEEvent()
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            event.event = value
        elif field == "data":
            event.data = f"{event.data}\n{value}" if event.data else value
        elif field == "id":
            event.id = value
        elif field == "retry":
            try:
                event.retry = int(value)
            except ValueError:
                pass
    if event.data or event.event != "message":
        yield event
