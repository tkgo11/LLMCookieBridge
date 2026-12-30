from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..exceptions import AuthenticationError, ParseError
from ..types import ChatChunk
from ..utils import compact_json
from ._common import iter_sse_json, openai_delta_text, openai_finish_reason, stream_official_chat
from .base import BaseProvider


class ZaiProvider(BaseProvider):
    """Z.ai provider (chat.z.ai) — Zhipu's international GLM chat app.

    Z.ai previously issued guest JWTs. Explicit api_key selects the documented, potentially billed API instead of web sessions.

    Example (anonymous)::

        bridge = LLMCookieBridge.create("zai")

    Example (authenticated)::

        bridge = LLMCookieBridge.create(
            "zai",
            auth_token=os.environ["ZAI_TOKEN"],
        )

    Provider-specific chat options:

    * ``model`` – Defaults to ``"GLM-4.6"``. Others include ``"GLM-4.5"``,
      ``"GLM-4.5-Air"``.
    * ``chat_id`` – Continue an existing chat session.
    * ``web_search`` – Enable web grounding (default ``False``).
    """

    provider_name = "zai"
    default_base_url = "https://chat.z.ai"

    _GUEST_PATH = "/api/v1/auths/guest"
    _NEW_CHAT_PATH = "/api/v2/chats/new"
    _COMPLETIONS_PATH = "/api/v2/chat/completions"

    DEFAULT_MODEL = "GLM-4.6"

    def __init__(self, *, auth_token: str | None = None, api_key: str | None = None, **kwargs: Any) -> None:
        self._official_api = api_key is not None
        self._explicit_web_token = bool(auth_token)
        if self._official_api:
            if not api_key:
                raise ValueError("Z.ai api_key must not be empty")
            if auth_token or kwargs.get("cookies") or kwargs.get("cookie_header"):
                raise ValueError("Z.ai API does not accept web session tokens or cookies")
            self.default_base_url = "https://api.z.ai"
            kwargs.setdefault("retry_max_attempts", 1)
        super().__init__(**kwargs)
        if self._official_api:
            self._auth_state["api_key"] = True
            self.client.headers["authorization"] = f"Bearer {api_key}"
        elif auth_token:
            self._auth_state["auth_token"] = auth_token
            self.client.headers["authorization"] = f"Bearer {auth_token}"

    async def refresh(self, force: bool = False) -> None:
        if self._official_api:
            return
        if self._auth_state.get("auth_token") and not force:
            return
        if self._explicit_web_token:
            raise AuthenticationError("Z.ai web session was rejected; renew the authorized session")
        # Anonymous access: request a guest JWT.
        try:
            response = await self.client.post(
                self._GUEST_PATH,
                content=compact_json({"nickname": "guest"}),
                headers={"content-type": "application/json"},
            )
        except httpx.HTTPError:
            response = None
        if response is not None and response.status_code < 400:
            try:
                data = response.json()
                token = (data.get("data") or {}).get("token") or data.get("token")
                if token:
                    self._auth_state["auth_token"] = token
                    self.client.headers["authorization"] = f"Bearer {token}"
                    return
            except (AttributeError, ValueError):
                pass
        raise AuthenticationError(
            "Z.ai guest session unavailable; use an authorized web session or explicit official api_key"
        )

    async def _new_chat(self, model: str) -> str:
        payload = {
            "title": "New Chat",
            "models": [model],
            "chat_mode": "normal",
            "chat_type": "t2t",
            "timestamp": int(time.time() * 1000),
        }
        response = await self.request(
            "POST", self._NEW_CHAT_PATH, content=compact_json(payload),
            headers={"content-type": "application/json"},
        )
        try:
            data = response.json()
        except ValueError as exc:
            raise ParseError("Invalid Z.ai chat creation response") from exc
        nested = data.get("data") if isinstance(data, dict) else None
        chat_id = nested.get("id") if isinstance(nested, dict) else None
        if not chat_id and isinstance(data, dict):
            chat_id = data.get("id")
        if not isinstance(chat_id, str) or not chat_id:
            raise ParseError("Z.ai did not return a valid chat ID")
        return chat_id

    async def stream_chat(self, message: str, **kwargs: Any) -> AsyncIterator[ChatChunk]:
        await self.ensure_authenticated()

        if self._official_api:
            payload = {
                "model": kwargs.get("model", "glm-5.4"),
                "messages": kwargs.get("messages") or [{"role": "user", "content": message}],
                "stream": True,
            }
            async for chunk in stream_official_chat(self, "/api/paas/v4/chat/completions", payload):
                yield chunk
            return
        model = kwargs.get("model", self.DEFAULT_MODEL)
        chat_id = kwargs.get("chat_id") or self._conversation_id
        if not chat_id:
            chat_id = await self._new_chat(model)
            self._conversation_id = chat_id

        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": message}],
            "stream": True,
            "chat_type": "t2t",
            "incremental_output": True,
            "feature_config": {"web_search_enabled": bool(kwargs.get("web_search"))},
        }

        latest_text = ""

        async with self.stream_request(
            "POST",
            f"{self._COMPLETIONS_PATH}?chat_id={chat_id}",
            content=compact_json(payload),
            headers={
                "content-type": "application/json",
                "accept": "text/event-stream",
                "source": "web",
            },
        ) as response:
            async for obj in iter_sse_json(response):
                token = openai_delta_text(obj)
                if token:
                    latest_text += token
                    yield ChatChunk(
                        provider=self.provider_name,
                        text=latest_text,
                        delta=token,
                        conversation_id=chat_id,
                        raw=obj,
                    )
                if openai_finish_reason(obj) in ("stop", "length"):
                    break

        yield ChatChunk(
            provider=self.provider_name,
            text=latest_text,
            delta="",
            done=True,
            conversation_id=chat_id,
        )
