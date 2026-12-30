from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..exceptions import ParseError
from ..types import ChatChunk
from ..utils import compact_json, random_uuid
from ._common import _bounded_lines
from .base import BaseProvider


class SciraProvider(BaseProvider):
    """Scira AI provider (scira.ai) — open-source AI search engine.

    Scira exposes a Vercel-AI-SDK ``/api/search`` endpoint that streams
    the current UI-message SSE protocol and legacy data-protocol frames.

    Example (anonymous)::

        bridge = LLMCookieBridge.create("scira")

    Provider-specific chat options:

    * ``model`` – Defaults to ``"scira-default"``.
    * ``group`` – Search group (``"web"``, ``"academic"``, etc.).
    """

    provider_name = "scira"
    default_base_url = "https://scira.ai"

    _CHAT_PATH = "/api/search"

    DEFAULT_MODEL = "scira-default"

    async def refresh(self, force: bool = False) -> None:
        if self._auth_state.get("primed") and not force:
            return
        with contextlib.suppress(httpx.HTTPError):
            await self.client.get("/")
        self._auth_state["primed"] = True

    async def stream_chat(self, message: str, **kwargs: Any) -> AsyncIterator[ChatChunk]:
        await self.ensure_authenticated()

        chat_id = kwargs.get("chat_id") or self._conversation_id or random_uuid()

        payload: dict[str, Any] = {
            "id": chat_id,
            "messages": [{"role": "user", "content": message, "parts": [{"type": "text", "text": message}]}],
            "model": kwargs.get("model", self.DEFAULT_MODEL),
            "group": kwargs.get("group", "web"),
            "timezone": "UTC",
            "isCustomInstructionsEnabled": False,
        }

        latest_text = ""
        modern_stream = False
        modern_finished = False

        async with self.stream_request(
            "POST",
            self._CHAT_PATH,
            content=compact_json(payload),
            headers={
                "content-type": "application/json",
                "accept": "*/*",
                "origin": self.base_url,
                "referer": f"{self.base_url}/",
            },
        ) as response:
            async for line in _bounded_lines(response):
                line = line.strip()
                if not line:
                    continue
                token = ""
                if line.startswith("0:"):
                    # Older AI SDK data protocol.
                    try:
                        token = json.loads(line[2:])
                    except ValueError:
                        continue
                elif line.startswith("data:"):
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        modern_finished = True
                        break
                    try:
                        event = json.loads(raw)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    modern_stream = True
                    event_type = event.get("type")
                    if event_type in ("error", "abort") or (
                        event_type == "finish" and event.get("finishReason") == "error"
                    ):
                        raise ParseError("Scira stream ended with a provider error")
                    if event_type == "finish":
                        modern_finished = True
                    elif event_type == "text-delta":
                        token = event.get("delta", "")
                if not isinstance(token, str) or not token:
                    continue
                latest_text += token
                yield ChatChunk(
                    provider=self.provider_name,
                    text=latest_text,
                    delta=token,
                    conversation_id=chat_id,
                    raw=line,
                )

        if modern_stream and not modern_finished:
            raise ParseError("Scira stream ended before its finish event")
        if not latest_text:
            raise ParseError("Scira stream returned no text")

        self._conversation_id = chat_id
        yield ChatChunk(
            provider=self.provider_name,
            text=latest_text,
            delta="",
            done=True,
            conversation_id=chat_id,
        )
