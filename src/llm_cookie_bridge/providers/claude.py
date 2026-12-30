from __future__ import annotations

from ..redaction import redact

import json
from collections.abc import AsyncIterator
from typing import Any

from ..exceptions import AuthenticationError, RateLimitError
from ..sse import iter_sse
from ..types import ChatChunk
from ..utils import compact_json, compute_delta, random_uuid
from ..verification import VerificationError, VerificationFailure
from .base import VerifiedProvider, _serialized_verify


class ClaudeProvider(VerifiedProvider):
    provider_name = "claude"
    default_base_url = "https://claude.ai"

    @_serialized_verify
    async def verify(self, force: bool = False) -> None:
        if self._auth_state.get("organization_id") and not force:
            return
        response = await self._verify_get(
            "/api/organizations", auth_message="Claude organization discovery failed"
        )
        try:
            payload = response.json()
        except ValueError as exc:
            raise VerificationError(
                self.provider_name,
                VerificationFailure.UNEXPECTED_RESPONSE,
                "Expected a Claude organization list",
                status_code=response.status_code,
            ) from exc
        if not isinstance(payload, list) or not payload:
            failure = (
                VerificationFailure.EXPIRED_COOKIE
                if isinstance(payload, list)
                else VerificationFailure.UNEXPECTED_RESPONSE
            )
            message = "Claude organization list was empty"
            raise VerificationError(
                self.provider_name, failure, message, status_code=response.status_code
            ) from AuthenticationError(message)
        try:
            org_id = payload[0].get("uuid")
        except AttributeError as exc:
            raise VerificationError(
                self.provider_name,
                VerificationFailure.UNEXPECTED_RESPONSE,
                "Expected a Claude organization object",
                status_code=response.status_code,
            ) from exc
        if not org_id:
            message = "Claude organization UUID missing"
            raise VerificationError(
                self.provider_name,
                VerificationFailure.PROVIDER_CHANGED,
                message,
                status_code=response.status_code,
            ) from AuthenticationError(message)
        self._auth_state["organization_id"] = org_id

    async def _create_chat(self) -> str:
        org_id = self._auth_state["organization_id"]
        payload = {"name": "", "uuid": random_uuid()}
        response = await self.request(
            "POST",
            f"/api/organizations/{org_id}/chat_conversations",
            content=compact_json(payload),
            headers={"content-type": "application/json"},
        )
        data = response.json()
        chat_id = data.get("uuid") or payload["uuid"]
        self._conversation_id = chat_id
        return chat_id

    async def stream_chat(self, message: str, **kwargs: Any) -> AsyncIterator[ChatChunk]:
        await self.ensure_authenticated()
        org_id = self._auth_state["organization_id"]
        conversation_id = kwargs.get("conversation_id") or self._conversation_id or await self._create_chat()
        payload: dict[str, Any] = {
            "prompt": message,
            "timezone": kwargs.get("timezone", "UTC"),
            "attachments": kwargs.get("attachments", []),
            "files": kwargs.get("files", []),
        }
        if model := kwargs.get("model"):
            payload["model"] = model
        latest_text = ""
        async with self.stream_request(
            "POST",
            f"/api/organizations/{org_id}/chat_conversations/{conversation_id}/completion",
            content=compact_json(payload),
            headers={
                "content-type": "application/json",
                "accept": "text/event-stream",
                "referer": f"{self.base_url}/chat/{conversation_id}",
                "origin": self.base_url,
            },
        ) as response:
            async for event in iter_sse(response):
                if not event.data:
                    continue
                try:
                    item = json.loads(event.data)
                except json.JSONDecodeError:
                    continue
                if "error" in item:
                    error = item["error"]
                    if isinstance(error, dict) and error.get("resets_at"):
                        raise RateLimitError("Claude message rate limited")
                    raise AuthenticationError(f"Claude returned an error: {redact(str(error))}")
                completion = item.get("completion")
                if completion is None:
                    continue
                delta = compute_delta(completion, latest_text)
                latest_text = completion
                yield ChatChunk(
                    provider=self.provider_name,
                    text=completion,
                    delta=delta,
                    conversation_id=conversation_id,
                    raw=item,
                )
        self._conversation_id = conversation_id
        yield ChatChunk(
            provider=self.provider_name,
            text=latest_text,
            delta="",
            done=True,
            conversation_id=conversation_id,
        )
