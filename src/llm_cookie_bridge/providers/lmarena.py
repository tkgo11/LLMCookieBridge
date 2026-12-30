from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from ..exceptions import AuthenticationError
from ..types import ChatChunk
from ._common import stream_official_chat
from .base import BaseProvider


class LMArenaProvider(BaseProvider):
    """Arena (formerly LMArena) through its documented API.

    Consumer website automation is not supported. Supply an Arena API key
    explicitly as auth_token. API calls may incur charges.
    """

    provider_name = "lmarena"
    default_base_url = "https://api.arena.ai"
    DEFAULT_MODEL = "arena-auto"

    def __init__(self, *, auth_token: str | None = None, **kwargs: Any) -> None:
        if kwargs.get("cookies") or kwargs.get("cookie_header"):
            raise ValueError("Arena API does not accept web session cookies")
        kwargs.setdefault("retry_max_attempts", 1)
        super().__init__(**kwargs)
        if auth_token:
            self._auth_state["auth_token"] = auth_token
            self.client.headers["authorization"] = f"Bearer {auth_token}"

    async def refresh(self, force: bool = False) -> None:
        if not self._auth_state.get("auth_token"):
            raise AuthenticationError("Arena requires an official API key as auth_token")

    async def stream_chat(self, message: str, **kwargs: Any) -> AsyncIterator[ChatChunk]:
        await self.ensure_authenticated()
        payload = {
            "model": kwargs.get("model", self.DEFAULT_MODEL),
            "messages": kwargs.get("messages") or [{"role": "user", "content": message}],
            "stream": True,
        }
        async for chunk in stream_official_chat(self, "/v1/chat/completions", payload):
            yield chunk
