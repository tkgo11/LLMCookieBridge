from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .redaction import redact


@dataclass(slots=True)
class CookieRefreshResult:
    cookies: dict[str, str] = field(default_factory=dict)
    cookie_header: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        cookies = {redact(key): redact(value) for key, value in self.cookies.items()}
        header = redact(self.cookie_header) if self.cookie_header is not None else None
        # Metadata can contain provider-specific authentication state.
        return f"CookieRefreshResult(cookies={cookies!r}, cookie_header={header!r}, metadata=<redacted>)"


@dataclass(slots=True)
class ChatChunk:
    provider: str
    text: str
    delta: str
    done: bool = False
    conversation_id: str | None = None
    message_id: str | None = None
    raw: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ChatResponse:
    provider: str
    text: str
    conversation_id: str | None = None
    message_id: str | None = None
    raw_events: list[Any] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
