from __future__ import annotations

import json
import warnings
from collections.abc import AsyncIterator
from typing import Any, TYPE_CHECKING

import httpx

from .._limits import MAX_SSE_LINE_BYTES, MAX_STREAM_BYTES
from ..exceptions import ParseError
from ..types import ChatChunk

if TYPE_CHECKING:
    from .base import BaseProvider


async def _bounded_lines(response: httpx.Response) -> AsyncIterator[str]:
    """Split decoded response bytes without buffering an unbounded line."""
    line = bytearray()
    total = 0
    pending_cr = False
    async for chunk in response.aiter_bytes():
        for byte in chunk:
            total += 1
            if total > MAX_STREAM_BYTES:
                raise ParseError("Provider stream exceeds byte limit")
            if pending_cr:
                pending_cr = False
                if byte == 10:
                    continue
            if byte in (10, 13):
                yield line.decode(response.encoding or "utf-8", errors="replace")
                line.clear()
                pending_cr = byte == 13
            else:
                line.append(byte)
                if len(line) > MAX_SSE_LINE_BYTES:
                    raise ParseError("Provider stream line exceeds byte limit")
    if line:
        yield line.decode(response.encoding or "utf-8", errors="replace")


async def iter_sse_json(response: httpx.Response) -> AsyncIterator[Any]:
    """Yield parsed JSON objects from a ``data:``-style SSE response.

    Terminates early on the conventional ``data: [DONE]`` sentinel.
    Invalid JSON emits a warning and is skipped; provider error objects are
    yielded unchanged for the caller to handle.
    """
    async for line in _bounded_lines(response):
        if not line:
            continue
        if not line.startswith("data:"):
            continue
        raw = line[5:].strip()
        if not raw:
            continue
        if raw == "[DONE]":
            return
        try:
            yield json.loads(raw)
        except json.JSONDecodeError as exc:
            warnings.warn(f"Invalid JSON in SSE data: {exc}", RuntimeWarning, stacklevel=2)


async def iter_jsonl(response: httpx.Response) -> AsyncIterator[Any]:
    """Yield parsed JSON objects from a newline-delimited JSON response."""
    async for line in _bounded_lines(response):
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def openai_delta_text(obj: Any) -> str:
    """Extract the text delta from an OpenAI-style chat completion chunk."""
    if not isinstance(obj, dict):
        return ""
    choices = obj.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    choice = choices[0]
    delta = choice.get("delta") or choice.get("message") or {}
    if not isinstance(delta, dict):
        return ""
    return delta.get("content") or ""


def openai_finish_reason(obj: Any) -> str | None:
    """Return ``finish_reason`` from an OpenAI-style chunk, if present."""
    if not isinstance(obj, dict):
        return None
    choices = obj.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return None
    return choices[0].get("finish_reason")


async def stream_official_chat(
    provider: BaseProvider, path: str, payload: dict[str, Any]
) -> AsyncIterator[ChatChunk]:
    """Stream an explicitly selected, documented OpenAI-compatible API."""
    latest_text = ""
    response_id = None
    async with provider.stream_request(
        "POST", path, json=payload,
        headers={"accept": "text/event-stream"}, retry_on_auth=False,
    ) as response:
        async for obj in iter_sse_json(response):
            if isinstance(obj, dict):
                if obj.get("error"):
                    raise ParseError("Provider returned a stream error")
                if isinstance(obj.get("id"), str):
                    response_id = obj["id"]
            token = openai_delta_text(obj)
            if isinstance(token, str) and token:
                latest_text += token
                yield ChatChunk(provider=provider.provider_name, text=latest_text,
                                delta=token, message_id=response_id, raw=obj)
            if openai_finish_reason(obj) in ("stop", "length"):
                break
    if not latest_text:
        raise ParseError("Provider stream returned no text")
    yield ChatChunk(provider=provider.provider_name, text=latest_text,
                    delta="", done=True, message_id=response_id)
