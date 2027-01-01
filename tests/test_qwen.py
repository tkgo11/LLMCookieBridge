"""Mock-transport tests for the Qwen Chat provider."""
from __future__ import annotations

import json
from urllib.parse import quote

import httpx
import pytest

from llm_cookie_bridge import LLMCookieBridge


def _sse(*chunks: str, done: bool = True) -> str:
    parts = [f"data: {c}\n\n" for c in chunks]
    if done:
        parts.append("data: [DONE]\n\n")
    return "".join(parts)


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_id", ["a&b", "a=b", "a#b", "a/b", "a b", "聊天"])
async def test_qwen_encodes_chat_id_as_one_query_value(chat_id: str) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=_sse())

    async with LLMCookieBridge.create(
        "qwen", auth_token="tok", transport=httpx.MockTransport(handler)
    ) as bridge:
        response = await bridge.chat("Hi", chat_id=chat_id)

    assert len(requests) == 1
    url = requests[0].url
    assert url.path == "/api/v2/chat/completions"
    assert url.fragment == ""
    assert list(url.params.multi_items()) == [("chat_id", chat_id)]
    assert url.query == f"chat_id={quote(chat_id, safe='')}".encode()
    assert response.conversation_id == chat_id


@pytest.mark.asyncio
async def test_qwen_uuid_chat_id_url_is_unchanged() -> None:
    chat_id = "123e4567-e89b-12d3-a456-426614174000"
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=_sse())

    async with LLMCookieBridge.create(
        "qwen", auth_token="tok", transport=httpx.MockTransport(handler)
    ) as bridge:
        await bridge.chat("Hi", chat_id=chat_id)

    assert str(requests[0].url) == f"https://chat.qwen.ai/api/v2/chat/completions?chat_id={chat_id}"


@pytest.mark.asyncio
async def test_qwen_encodes_upstream_chat_id() -> None:
    chat_id = "id&admin=true#/other path=聊天"
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/api/v2/chats/new":
            return httpx.Response(200, json={"data": {"id": chat_id}})
        return httpx.Response(200, text=_sse())

    async with LLMCookieBridge.create(
        "qwen", auth_token="tok", transport=httpx.MockTransport(handler)
    ) as bridge:
        response = await bridge.chat("Hi")

    assert len(requests) == 2
    url = requests[1].url
    assert url.path == "/api/v2/chat/completions"
    assert url.fragment == ""
    assert list(url.params.multi_items()) == [("chat_id", chat_id)]
    assert url.query == f"chat_id={quote(chat_id, safe='')}".encode()
    assert response.conversation_id == chat_id


@pytest.mark.asyncio
async def test_qwen_stream_chat() -> None:
    chunks = [
        json.dumps({"choices": [{"delta": {"role": "assistant", "content": "Hello"}, "finish_reason": None}]}),
        json.dumps({"choices": [{"delta": {"role": "assistant", "content": " Qwen!"}, "finish_reason": "stop"}]}),
    ]
    body = _sse(*chunks)
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert "Bearer test-qwen-token" in request.headers.get("authorization", "")
        payload = json.loads(request.content)
        seen.append(payload)
        if request.url.path == "/api/v2/chats/new":
            return httpx.Response(200, json={"data": {"id": "chat-1"}})
        assert request.url.path == "/api/v2/chat/completions"
        assert "chat_id=chat-1" in str(request.url)
        assert payload["model"] == "qwen-plus-latest"
        assert payload["stream"] is True
        return httpx.Response(200, text=body)

    bridge = LLMCookieBridge.create(
        "qwen",
        auth_token="test-qwen-token",
        transport=httpx.MockTransport(handler),
    )
    async with bridge:
        response = await bridge.chat("Hi!")

    assert response.text == "Hello Qwen!"
    assert response.provider == "qwen"
    assert response.conversation_id == "chat-1"
    assert seen[0]["models"] == ["qwen-plus-latest"]


@pytest.mark.asyncio
async def test_qwen_custom_model_and_web_search() -> None:
    captured: list[dict] = []
    body = _sse(
        json.dumps({"choices": [{"delta": {"content": "result"}, "finish_reason": "stop"}]})
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v2/chats/new":
            return httpx.Response(200, json={"data": {"id": "c9"}})
        captured.append(json.loads(request.content))
        return httpx.Response(200, text=body)

    bridge = LLMCookieBridge.create(
        "qwen",
        auth_token="tok",
        transport=httpx.MockTransport(handler),
    )
    async with bridge:
        await bridge.chat("Latest news?", model="qwen-max-latest", web_search=True)

    assert captured[0]["model"] == "qwen-max-latest"
    msg = captured[0]["messages"][0]
    assert msg["feature_config"]["web_search_enabled"] is True


def test_qwen_instantiation() -> None:
    bridge = LLMCookieBridge.create(
        "qwen",
        auth_token="test-qwen-token",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text="")),
    )
    assert bridge.provider.provider_name == "qwen"


def test_qwen_default_model() -> None:
    from llm_cookie_bridge.providers.qwen import QwenProvider

    assert QwenProvider.DEFAULT_MODEL == "qwen-plus-latest"
