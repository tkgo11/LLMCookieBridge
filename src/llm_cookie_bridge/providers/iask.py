from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..exceptions import ParseError
from ..types import ChatChunk
from ..utils import compact_json, random_uuid
from ._common import iter_sse_json, openai_delta_text
from .base import BaseProvider


class IAskProvider(BaseProvider):
    """iAsk.ai provider — legacy web chat or explicit official API via api_key.

    Example (anonymous)::

        bridge = LLMCookieBridge.create("iask")

    Provider-specific chat options:

    * ``mode`` – ``"detail"`` (default), ``"summary"``, ``"expert"``.
    * ``chat_id`` – Continue an existing session.
    """

    provider_name = "iask"
    default_base_url = "https://iask.ai"

    _CHAT_PATH = "/api/v1/chat"

    def __init__(self, *, api_key: str | None = None, **kwargs: Any) -> None:
        self._official_api = api_key is not None
        if self._official_api:
            if not api_key:
                raise ValueError("iAsk api_key must not be empty")
            if kwargs.get("cookies") or kwargs.get("cookie_header"):
                raise ValueError("iAsk API does not accept web session cookies")
            self.default_base_url = "https://api.iask.ai"
            kwargs.setdefault("retry_max_attempts", 1)
        super().__init__(**kwargs)
        if self._official_api:
            self._auth_state["api_key"] = True
            self.client.headers["authorization"] = f"Bearer {api_key}"

    async def refresh(self, force: bool = False) -> None:
        if self._official_api:
            return
        if self._auth_state.get("primed") and not force:
            return
        # Prime anonymous session cookies.
        with contextlib.suppress(httpx.HTTPError):
            await self.client.get("/")
        self._auth_state["primed"] = True

    async def stream_chat(self, message: str, **kwargs: Any) -> AsyncIterator[ChatChunk]:
        await self.ensure_authenticated()

        if self._official_api:
            response = await self.request(
                "POST", "/v1/query", json={
                    "prompt": message, "mode": kwargs.get("mode", "question"),
                    "detail_level": kwargs.get("detail_level", "detailed"), "stream": False,
                }, retry_on_auth=False,
            )
            try:
                result = response.json()
            except ValueError as exc:
                raise ParseError("Invalid iAsk API response") from exc
            data = result.get("response") if isinstance(result, dict) else None
            answer = data.get("message") if isinstance(data, dict) else None
            if not isinstance(answer, str) or not answer:
                raise ParseError("iAsk API returned no answer")
            yield ChatChunk(provider=self.provider_name, text=answer, delta=answer,
                            done=True, raw=result, metadata={"streaming": False})
            return

        chat_id = kwargs.get("chat_id") or self._conversation_id or random_uuid()

        payload: dict[str, Any] = {
            "query": message,
            "mode": kwargs.get("mode", "detail"),
            "chat_id": chat_id,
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
                token = openai_delta_text(obj)
                if not token and isinstance(obj, dict):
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
