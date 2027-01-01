from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any

from ..exceptions import AuthenticationError, BridgeError, RateLimitError
from ..redaction import redact
from ..sse import iter_sse
from ..types import ChatChunk
from ..utils import compact_json, compute_delta, random_uuid
from ..verification import VerificationError, VerificationFailure
from .base import VerifiedProvider, _serialized_verify


_ERROR_TYPES = {"error", "moderation", "moderation_error", "rate_limit", "rate_limit_error"}


def _stream_error(event_type: str, data: str, item: Any) -> BridgeError | None:
    event_type = event_type.lower().replace("-", "_")
    payload_type = item.get("type") if isinstance(item, dict) else None
    payload_type = payload_type.lower().replace("-", "_") if isinstance(payload_type, str) else ""
    if not (
        event_type in _ERROR_TYPES
        or payload_type in _ERROR_TYPES
        or (isinstance(item, dict) and item.get("error") not in (None, False, ""))
    ):
        return None

    # Only inspect explicit error events; ordinary assistant text may mention these words.
    details = f"{event_type} {data}".lower().replace("_", " ").replace("-", " ")
    message = f"ChatGPT stream error: {redact(data)}"
    if re.search(r"\b(unauthorized|unauthenticated|authentication|invalid token|expired token|token expired|token has expired|invalid api key|401|403)\b", details):
        return AuthenticationError(message)
    if re.search(r"\b(rate limit|rate limited|too many requests|usage limit|429)\b", details):
        return RateLimitError(message)
    return BridgeError(message)


class ChatGPTProvider(VerifiedProvider):
    provider_name = "chatgpt"
    default_base_url = "https://chatgpt.com"

    def __init__(self, *, access_token: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if access_token:
            self._auth_state["access_token"] = access_token
            self.client.headers["authorization"] = f"Bearer {access_token}"
            self.client.headers["accept"] = "text/event-stream"
            self.client.headers["content-type"] = "application/json"

    @_serialized_verify
    async def verify(self, force: bool = False) -> None:
        if self._auth_state.get("access_token") and not force:
            return
        response = await self._verify_get(
            "/api/auth/session", auth_message="ChatGPT session bootstrap failed"
        )
        try:
            payload = response.json()
            token = payload.get("accessToken") or payload.get("access_token")
        except (AttributeError, ValueError) as exc:
            raise VerificationError(
                self.provider_name,
                VerificationFailure.UNEXPECTED_RESPONSE,
                "Expected a ChatGPT session object",
                status_code=response.status_code,
            ) from exc
        if not token:
            failure = (
                VerificationFailure.EXPIRED_COOKIE
                if not payload or "accessToken" in payload or "access_token" in payload
                else VerificationFailure.PROVIDER_CHANGED
            )
            message = "ChatGPT access token not present in session response"
            raise VerificationError(
                self.provider_name, failure, message, status_code=response.status_code
            ) from AuthenticationError(message)
        self._auth_state["access_token"] = token
        self._auth_state["session"] = payload
        self.client.headers["authorization"] = f"Bearer {token}"
        self.client.headers["accept"] = "text/event-stream"
        self.client.headers["content-type"] = "application/json"

    async def stream_chat(self, message: str, **kwargs: Any) -> AsyncIterator[ChatChunk]:
        await self.ensure_authenticated()
        conversation_id = kwargs.get("conversation_id") or self._conversation_id
        parent_id = kwargs.get("parent_id") or self._message_id or random_uuid()
        payload = {
            "action": "next",
            "messages": [
                {
                    "id": random_uuid(),
                    "role": "user",
                    "author": {"role": "user"},
                    "content": {"content_type": "text", "parts": [message]},
                }
            ],
            "conversation_id": conversation_id,
            "parent_message_id": parent_id,
            "model": kwargs.get("model", "auto"),
            "history_and_training_disabled": kwargs.get("disable_history", False),
        }
        latest_text = ""
        latest_parent = parent_id
        async with self.stream_request(
            "POST",
            "/backend-api/conversation",
            content=compact_json(payload),
            headers={"content-type": "application/json"},
        ) as response:
            async for event in iter_sse(response):
                if event.data == "[DONE]":
                    break
                try:
                    item = json.loads(event.data)
                except json.JSONDecodeError:
                    error = _stream_error(event.event, event.data, None)
                    if error:
                        raise error
                    continue
                error = _stream_error(event.event, event.data, item)
                if error:
                    raise error
                if not isinstance(item, dict):
                    continue
                message_obj = item.get("message") or {}
                author = (message_obj.get("author") or {}).get("role")
                if author != "assistant":
                    continue
                parts = ((message_obj.get("content") or {}).get("parts") or [])
                text = parts[0] if parts else ""
                if not text:
                    continue
                delta = compute_delta(text, latest_text)
                latest_text = text
                conversation_id = item.get("conversation_id") or conversation_id
                latest_parent = message_obj.get("id") or latest_parent
                self._conversation_id = conversation_id
                self._message_id = latest_parent
                yield ChatChunk(
                    provider=self.provider_name,
                    text=text,
                    delta=delta,
                    conversation_id=conversation_id,
                    message_id=latest_parent,
                    raw=item,
                    metadata={"finish_details": (message_obj.get("metadata") or {}).get("finish_details")},
                )
        yield ChatChunk(
            provider=self.provider_name,
            text=latest_text,
            delta="",
            done=True,
            conversation_id=conversation_id,
            message_id=latest_parent,
        )
