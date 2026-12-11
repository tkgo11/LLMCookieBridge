from __future__ import annotations

import httpx
import pytest

from llm_cookie_bridge import (
    AuthenticationError,
    LLMCookieBridge,
    VerificationError,
    VerificationFailure,
)


@pytest.mark.asyncio
async def test_claude_discovers_org_creates_chat_and_streams() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/organizations":
            return httpx.Response(200, json=[{"uuid": "org-1"}])
        if request.url.path == "/api/organizations/org-1/chat_conversations":
            return httpx.Response(201, json={"uuid": "chat-1"})
        if request.url.path == "/api/organizations/org-1/chat_conversations/chat-1/completion":
            body = 'data: {"completion":"Hello from Claude"}\n\n'
            return httpx.Response(200, text=body)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    bridge = LLMCookieBridge.create(
        "claude",
        cookie_header="sessionKey=abc",
        transport=httpx.MockTransport(handler),
    )
    async with bridge:
        response = await bridge.chat("hi")

    assert response.text == "Hello from Claude"
    assert response.conversation_id == "chat-1"


@pytest.mark.asyncio
async def test_claude_refresh_retries_organization_discovery() -> None:
    responses = iter(
        [
            httpx.Response(429, json={"error": {"type": "rate_limit_error"}}),
            httpx.Response(200, json=[{"uuid": "org-1"}]),
        ]
    )
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/organizations"
        assert request.headers["cookie"] == "sessionKey=abc"
        return next(responses)

    async with LLMCookieBridge.create(
        "claude",
        cookie_header="sessionKey=abc",
        transport=httpx.MockTransport(handler),
        verification_sleeper=sleep,
    ) as bridge:
        await bridge.refresh()
        await bridge.refresh()  # The second refresh uses the cached organization.

    assert len(delays) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "failure", "message"),
    [
        ([], VerificationFailure.EXPIRED_COOKIE, "organization list was empty"),
        ({}, VerificationFailure.UNEXPECTED_RESPONSE, "organization list was empty"),
        (
            [{"name": "recorded-organization"}],
            VerificationFailure.PROVIDER_CHANGED,
            "organization UUID missing",
        ),
    ],
)
async def test_claude_organization_payload_failure(
    payload: object, failure: VerificationFailure, message: str
) -> None:
    async with LLMCookieBridge.create(
        "claude",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)),
    ) as bridge:
        with pytest.raises(VerificationError) as error:
            await bridge.verify()
        assert error.value.failure is failure
        assert error.value.status_code == 200

        with pytest.raises(AuthenticationError, match=message):
            await bridge.refresh()
