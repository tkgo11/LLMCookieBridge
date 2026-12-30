from __future__ import annotations

import inspect
import json
import re
import uuid
from typing import Any

from .types import CookieRefreshResult

_COOKIE_PAIR_RE = re.compile(r"\s*([^=;\s]+)=([^;]*)")
_FRAME_LENGTH_RE = re.compile(r"([0-9]+)\n")
_MAX_FRAME_UNITS = 16 * 1024 * 1024


def _utf16_prefix_length(text: str, start: int, units: int) -> int | None:
    """Return the end index for a complete UTF-16 prefix, or None."""
    end = start
    used = 0
    while end < len(text) and used < units:
        width = 2 if ord(text[end]) > 0xFFFF else 1
        if used + width > units:
            return None
        used += width
        end += 1
    return end if used == units else None


def parse_cookie_header(cookie_header: str | None) -> dict[str, str]:
    if not cookie_header:
        return {}
    cookies: dict[str, str] = {}
    for part in cookie_header.split(";"):
        part = part.strip()
        if not part:
            continue
        match = _COOKIE_PAIR_RE.match(part)
        if match:
            cookies[match.group(1)] = match.group(2)
    return cookies


def merge_cookies(*cookie_maps: dict[str, str] | None) -> dict[str, str]:
    merged: dict[str, str] = {}
    for cookie_map in cookie_maps:
        if cookie_map:
            merged.update({k: v for k, v in cookie_map.items() if v is not None})
    return merged


def compact_json(data: Any) -> str:
    return json.dumps(data, separators=(",", ":"))


def nested_get(data: Any, path: list[int | str], default: Any = None) -> Any:
    current = data
    for key in path:
        if isinstance(key, bool):
            return default
        if isinstance(key, int):
            if isinstance(current, list) and -len(current) <= key < len(current):
                current = current[key]
                continue
            if isinstance(current, dict) and str(key) in current:
                current = current[str(key)]
                continue
            return default
        if isinstance(current, dict) and key in current:
            current = current[key]
            continue
        return default
    return default if current is None else current


def compute_delta(current: str, previous: str) -> str:
    if not previous:
        return current
    if current.startswith(previous):
        return current[len(previous) :]
    # A rewrite cannot be represented as an append; return the new snapshot.
    return current


def random_uuid() -> str:
    return str(uuid.uuid4())


async def maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def normalize_refresh_result(value: Any) -> CookieRefreshResult:
    if isinstance(value, CookieRefreshResult):
        return value
    if isinstance(value, dict):
        return CookieRefreshResult(cookies=value)
    if value is None:
        return CookieRefreshResult()
    raise TypeError(f"Unsupported refresh callback result: {type(value)!r}")


def parse_length_prefixed_json_frames(buffer: str) -> tuple[list[Any], str]:
    prefix = ")]}'"
    # Keep an incomplete anti-XSSI marker until it can be recognized.
    leading = len(buffer) - len(buffer.lstrip())
    candidate = buffer[leading:]
    if candidate and prefix.startswith(candidate) and candidate != prefix:
        return [], buffer
    content = candidate.removeprefix(prefix) if candidate.startswith(prefix) else buffer
    consumed = 0
    frames: list[Any] = []
    total = len(content)

    while consumed < total:
        while consumed < total and content[consumed].isspace():
            consumed += 1
        if consumed >= total:
            break
        match = _FRAME_LENGTH_RE.match(content, pos=consumed)
        if not match:
            break
        digits = match.group(1).lstrip("0") or "0"
        # Compare as text before conversion, including for Python's integer limit.
        limit = str(_MAX_FRAME_UNITS)
        if len(digits) > len(limit) or (len(digits) == len(limit) and digits > limit):
            break
        size = int(digits)
        start = match.end()
        end = _utf16_prefix_length(content, start, size)
        if end is None:
            break
        chunk = content[start:end].strip()
        consumed = end
        if not chunk:
            continue
        try:
            parsed = json.loads(chunk)
        except (ValueError, RecursionError):
            continue
        if isinstance(parsed, list):
            frames.extend(parsed)
        else:
            frames.append(parsed)
    return frames, content[consumed:]
