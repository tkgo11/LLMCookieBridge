from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..exceptions import AuthenticationError, ParseError
from ..types import ChatChunk
from ..utils import compact_json, random_uuid
from ._common import iter_sse_json
from .base import BaseProvider


class FeloProvider(BaseProvider):
    """Felo AI provider (felo.ai) — multilingual AI search chat.

    Authentication: session cookies from https://felo.ai (anonymous queries
    were previously available). The official API is explicitly selected with
    api_key and may incur charges; it returns a complete answer rather than live tokens.

    Example::

        bridge = LLMCookieBridge.create("felo")

    Provider-specific chat options:

    * ``chat_id`` – Continue an existing thread.
    """

    provider_name = "felo"
    default_base_url = "https://felo.ai"

    _CHAT_PATH = "/api/search/chat"

    def __init__(self, *, api_key: str | None = None, **kwargs: Any) -> None:
        self._official_api = api_key is not None
        if self._official_api:
            if not api_key:
                raise ValueError("Felo api_key must not be empty")
            if kwargs.get("cookies") or kwargs.get("cookie_header"):
                raise ValueError("Felo API does not accept web session cookies")
            self.default_base_url = "https://openapi.felo.ai"
            kwargs.setdefault("retry_max_attempts", 1)
        super().__init__(**kwargs)
        if self._official_api:
            self.client.headers["authorization"] = f"Bearer {api_key}"
            self._auth_state["api_key"] = True

    async def refresh(self, force: bool = False) -> None:
        if self._official_api:
            return
        if self._auth_state.get("primed") and not force:
            return
        try:
            response = await self.client.get("/")
        except httpx.HTTPError:
            response = None
        if response is not None and response.status_code >= 400:
            raise AuthenticationError(
                f"Felo session bootstrap failed: HTTP {response.status_code}"
            )
        self._auth_state["primed"] = True

    async def stream_chat(self, message: str, **kwargs: Any) -> AsyncIterator[ChatChunk]:
        await self.ensure_authenticated()

        if self._official_api:
            response = await self.request(
                "POST", "/v2/chat", json={"query": message, "accept_language": kwargs.get("lang", "en")},
                retry_on_auth=False,
            )
            try:
                result = response.json()
            except ValueError as exc:
                raise ParseError("Invalid Felo API response") from exc
            if not isinstance(result, dict) or result.get("status") != 200 or result.get("code") != "OK":
                raise ParseError("Felo API returned an unsuccessful response")
            data = result.get("data")
            answer = data.get("answer") if isinstance(data, dict) else None
            if not isinstance(answer, str) or not answer:
                raise ParseError("Felo API returned no answer")
            yield ChatChunk(
                provider=self.provider_name, text=answer, delta=answer, done=True,
                conversation_id=data.get("id"), message_id=data.get("message_id"),
                raw=result, metadata={"streaming": False, "resources": data.get("resources", [])},
            )
            return

        chat_id = kwargs.get("chat_id") or self._conversation_id or random_uuid()

        payload: dict[str, Any] = {
            "query": message,
            "chat_id": chat_id,
            "lang": kwargs.get("lang", "en"),
        }

        latest_text = ""

        async with self.stream_request(
            "POST",
            self._CHAT_PATH,
            content=compact_json(payload),
            headers={
                "content-type": "application/json",
                "accept": "text/event-stream",
                "origin": self.base_url,
                "referer": f"{self.base_url}/",
            },
        ) as response:
            async for obj in iter_sse_json(response):
                if not isinstance(obj, dict):
                    continue
                token = obj.get("text") or obj.get("content") or obj.get("answer") or ""
                if not token:
                    continue
                latest_text += token
                yield ChatChunk(
                    provider=self.provider_name,
                    text=latest_text,
                    delta=token,
                    conversation_id=chat_id,
                    raw=obj,
                )

        self._conversation_id = chat_id
        yield ChatChunk(
            provider=self.provider_name,
            text=latest_text,
            delta="",
            done=True,
            conversation_id=chat_id,
        )
