from __future__ import annotations

import json

import httpx
import pytest

from llm_cookie_bridge import (
    AuthenticationError,
    BridgeError,
    LLMCookieBridge,
    RateLimitError,
    VerificationError,
    VerificationFailure,
)


def _stream_bridge(body: str) -> LLMCookieBridge:
    return LLMCookieBridge.create(
        "chatgpt",
        access_token="test-token",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, text=body)),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "exception"),
    [
        ('data: {"error": {"message": "private failure"}}\n\n', BridgeError),
        ('event: error\ndata: private failure\n\n', BridgeError),
        ('data: {"type": "moderation", "message": "private rejection"}\n\n', BridgeError),
        ('event: rate-limit\ndata: private limit\n\n', RateLimitError),
        ('data: {"error": {"code": "token_expired", "message": "private token"}}\n\n', AuthenticationError),
    ],
)
async def test_chatgpt_stream_errors_are_raised_and_redacted(body: str, exception: type[Exception]) -> None:
    async with _stream_bridge(body) as bridge:
        with pytest.raises(exception) as caught:
            await bridge.chat("hello")
    assert type(caught.value) is exception
    assert "private" not in str(caught.value)
    assert "<redacted sha256:" in str(caught.value)


@pytest.mark.asyncio
async def test_chatgpt_stream_skips_benign_events_and_preserves_deltas() -> None:
    def message(text: str) -> str:
        return "data: " + json.dumps({"conversation_id": "conv", "message": {
            "id": "msg", "author": {"role": "assistant"}, "content": {"parts": [text]}
        }}) + "\n\n"

    body = (
        ': keepalive\n\nevent: ping\ndata: {}\n\ndata: not-json\n\n'
        'data: null\n\ndata: {"type": "status"}\n\n'
        + message("Hello") + message("Hello world") + 'data: [DONE]\n\n'
    )
    async with _stream_bridge(body) as bridge:
        chunks = [chunk async for chunk in bridge.stream("hello")]
    assert [(chunk.text, chunk.delta, chunk.done) for chunk in chunks] == [
        ("Hello", "Hello", False), ("Hello world", " world", False),
        ("Hello world", "", True),
    ]


@pytest.mark.asyncio
async def test_chatgpt_stream_error_after_delta_does_not_finish_successfully() -> None:
    body = ('data: {"message": {"author": {"role": "assistant"}, '
            '"content": {"parts": ["partial"]}}}\n\n'
            'event: error\ndata: failure\n\n')
    async with _stream_bridge(body) as bridge:
        chunks = []
        with pytest.raises(BridgeError):
            async for chunk in bridge.stream("hello"):
                chunks.append(chunk)
    assert len(chunks) == 1 and chunks[0].text == "partial" and not chunks[0].done


@pytest.mark.asyncio
async def test_chatgpt_cookie_bootstrap_and_stream() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/api/auth/session":
            return httpx.Response(200, json={"accessToken": "jwt-token"})
        if request.url.path == "/backend-api/conversation":
            body = (
                "data: "
                + json.dumps(
                    {
                        "conversation_id": "conv-1",
                        "message": {
                            "id": "msg-1",
                            "author": {"role": "assistant"},
                            "content": {"parts": ["Hello"]},
                            "metadata": {"finish_details": {"type": "stop"}},
                            "end_turn": True,
                        },
                    }
                )
                + "\n\n"
                + "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=body)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    bridge = LLMCookieBridge.create(
        "chatgpt",
        cookies={"__Secure-next-auth.session-token": "cookie"},
        transport=httpx.MockTransport(handler),
    )
    async with bridge:
        response = await bridge.chat("hello")

    assert response.text == "Hello"
    assert response.conversation_id == "conv-1"
    assert calls == ["GET /api/auth/session", "POST /backend-api/conversation"]


@pytest.mark.asyncio
async def test_chatgpt_reuses_last_message_id_for_follow_up_turns() -> None:
    parent_ids: list[str | None] = []
    responses = iter(
        [
            {
                "conversation_id": "conv-1",
                "message": {
                    "id": "msg-1",
                    "author": {"role": "assistant"},
                    "content": {"parts": ["Hello"]},
                    "metadata": {"finish_details": {"type": "stop"}},
                    "end_turn": True,
                },
            },
            {
                "conversation_id": "conv-1",
                "message": {
                    "id": "msg-2",
                    "author": {"role": "assistant"},
                    "content": {"parts": ["Back again"]},
                    "metadata": {"finish_details": {"type": "stop"}},
                    "end_turn": True,
                },
            },
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/auth/session":
            return httpx.Response(200, json={"accessToken": "jwt-token"})
        if request.url.path == "/backend-api/conversation":
            payload = json.loads(request.content.decode())
            parent_ids.append(payload.get("parent_message_id"))
            body = "data: " + json.dumps(next(responses)) + "\n\n" + "data: [DONE]\n\n"
            return httpx.Response(200, text=body)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    bridge = LLMCookieBridge.create(
        "chatgpt",
        cookies={"__Secure-next-auth.session-token": "cookie"},
        transport=httpx.MockTransport(handler),
    )
    async with bridge:
        await bridge.chat("hello")
        await bridge.chat("follow up")

    assert parent_ids[0] is not None
    assert parent_ids[1] == "msg-1"


@pytest.mark.asyncio
async def test_chatgpt_refresh_retries_session_bootstrap() -> None:
    responses = iter(
        [
            httpx.Response(503, json={"detail": "Service unavailable"}),
            httpx.Response(200, json={"access_token": "jwt-token"}),
        ]
    )
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/auth/session"
        assert request.headers["cookie"] == "__Secure-next-auth.session-token=cookie"
        return next(responses)

    async with LLMCookieBridge.create(
        "chatgpt",
        cookies={"__Secure-next-auth.session-token": "cookie"},
        transport=httpx.MockTransport(handler),
        verification_sleeper=sleep,
    ) as bridge:
        await bridge.refresh()
        assert bridge.provider.client.headers["authorization"] == "Bearer jwt-token"
        await bridge.refresh()  # The second refresh uses the cached session.

    assert len(delays) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "failure"),
    [
        ({}, VerificationFailure.EXPIRED_COOKIE),
        ({"accessToken": None}, VerificationFailure.EXPIRED_COOKIE),
        ({"user": {"id": "recorded-user"}}, VerificationFailure.PROVIDER_CHANGED),
    ],
)
async def test_chatgpt_session_payload_failure(
    payload: dict[str, object], failure: VerificationFailure
) -> None:
    async with LLMCookieBridge.create(
        "chatgpt",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)),
    ) as bridge:
        with pytest.raises(VerificationError) as error:
            await bridge.verify()
        assert error.value.failure is failure
        assert error.value.status_code == 200

        with pytest.raises(AuthenticationError, match="access token not present"):
            await bridge.refresh()
