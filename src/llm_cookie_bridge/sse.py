from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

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


async def iter_sse(response: httpx.Response) -> AsyncIterator[SSEEvent]:
    event = SSEEvent()
    data_seen = False
    first_line = True
    async for line in response.aiter_lines():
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
