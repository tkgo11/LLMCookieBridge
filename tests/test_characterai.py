"""Mock-transport tests for the Character.AI provider."""
from __future__ import annotations

import json

import httpx
import pytest

from llm_cookie_bridge import AuthenticationError, BridgeError, LLMCookieBridge, ParseError, ProviderResponseError


@pytest.mark.asyncio
async def test_characterai_stream_chat() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "plus.character.ai/chat/user" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "user": {
                        "user": {
                            "id": "12345",
                            "username": "testuser",
                            "name": "Test User",
                        }
                    }
                },
            )
        if "chats/" in str(request.url) and request.method == "GET":
            return httpx.Response(200, json={"chats": [{"chat_id": "existing-chat-1"}]})
        if "turn/candidate" in str(request.url):
            frames = [
                {
                    "turn": {
                        "author": {"is_human": False, "name": "Char"},
                        "candidates": [
                            {
                                "candidate_id": "cand-1",
                                "raw_content": "Hello there!",
                                "is_final": False,
                            }
                        ],
                        "primary_candidate_id": "cand-1",
                    }
                },
                {
                    "turn": {
                        "author": {"is_human": False, "name": "Char"},
                        "candidates": [
                            {
                                "candidate_id": "cand-1",
                                "raw_content": "Hello there! How are you?",
                                "is_final": True,
                            }
                        ],
                        "primary_candidate_id": "cand-1",
                    }
                },
            ]
            body = "\n".join(json.dumps(f) for f in frames)
            return httpx.Response(200, text=body)
        return httpx.Response(200, json={})

    bridge = LLMCookieBridge.create(
        "characterai",
        auth_token="fake-token",
        character_id="test-char-123",
        transport=httpx.MockTransport(handler),
        allow_custom_base_url=True,
    )
    async with bridge:
        response = await bridge.chat("Hi!")

    assert response.text == "Hello there! How are you?"
    assert response.provider == "characterai"
    assert response.conversation_id == "existing-chat-1"


@pytest.mark.asyncio
async def test_characterai_requires_auth_token() -> None:
    bridge = LLMCookieBridge.create(
        "characterai",
        transport=httpx.MockTransport(lambda r: httpx.Response(401, text="unauthorized")),
        allow_custom_base_url=True,
    )
    with pytest.raises(AuthenticationError, match="requires an auth_token"):
        async with bridge:
            await bridge.chat("Hello")


def test_characterai_instantiation() -> None:
    bridge = LLMCookieBridge.create(
        "characterai",
        auth_token="fake-token",
        character_id="test-char-id",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})),
    )
    assert bridge.provider.provider_name == "characterai"


def _creation_bridge(create_response: httpx.Response, generation_response: httpx.Response) -> LLMCookieBridge:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chats/":
            return httpx.Response(200, json={"chats": []})
        if request.url.path == "/chat/":
            return create_response
        if request.url.path == "/turn/candidate/":
            return generation_response
        raise AssertionError(f"unexpected request: {request.url}")

    return LLMCookieBridge.create(
        "characterai", auth_token="fake", character_id="char",
        transport=httpx.MockTransport(handler), retry_max_attempts=1,
    )


@pytest.mark.asyncio
async def test_creation_http_failure_raises() -> None:
    bridge = _creation_bridge(httpx.Response(500, text="failed"), httpx.Response(200))
    async with bridge:
        with pytest.raises(ProviderResponseError, match="HTTP 500"):
            await bridge.chat("hello")


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{}, {"chat": {}}, {"chat": {"chat_id": 123}}])
async def test_malformed_creation_response_raises(body: dict) -> None:
    bridge = _creation_bridge(httpx.Response(200, json=body), httpx.Response(200))
    async with bridge:
        with pytest.raises(ParseError, match="creation"):
            await bridge.chat("hello")


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    '{"error": "rejected"}',
    '',
    '{"turn": {"candidates": [{"raw_content": "partial", "is_final": false}]}}',
])
async def test_generation_error_or_truncation_raises(body: str) -> None:
    bridge = _creation_bridge(
        httpx.Response(200, json={"chat": {"chat_id": "new"}}),
        httpx.Response(200, text=body),
    )
    async with bridge:
        with pytest.raises(BridgeError):
            await bridge.chat("hello")


@pytest.mark.asyncio
async def test_new_chat_normal_flow() -> None:
    frame = {"turn": {"candidates": [{"raw_content": "Hello", "is_final": True}]}}
    bridge = _creation_bridge(
        httpx.Response(200, json={"chat": {"chat_id": "new"}}),
        httpx.Response(200, text=json.dumps(frame)),
    )
    async with bridge:
        response = await bridge.chat("hello")
    assert response.text == "Hello"
    assert response.conversation_id == "new"
