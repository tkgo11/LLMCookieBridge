from typing import get_args
from unittest.mock import AsyncMock

import httpx
import pytest

from llm_cookie_bridge import ChatChunk, ChatResponse, LLMCookieBridge
from llm_cookie_bridge import providers
from llm_cookie_bridge.client import ProviderName, _PROVIDERS


@pytest.mark.parametrize("name", ["unknown", "", None, 42, []])
def test_invalid_provider_lists_valid_names(name):
    with pytest.raises(ValueError) as exc:
        LLMCookieBridge.create(name)
    assert "provider" in str(exc.value).lower()
    assert all(valid in str(exc.value) for valid in _PROVIDERS)


def test_registry_matches_public_declarations():
    assert set(get_args(ProviderName)) == set(_PROVIDERS)
    for name, cls in _PROVIDERS.items():
        assert cls.provider_name == name
        assert cls.__name__ in providers.__all__
        assert getattr(providers, cls.__name__) is cls


async def test_context_manager_closes_client_once():
    bridge = LLMCookieBridge.create("gemini", transport=httpx.MockTransport(lambda request: httpx.Response(200)))
    client = bridge.provider.client
    client.aclose = AsyncMock(wraps=client.aclose)
    async with bridge as entered:
        assert entered is bridge
        assert not client.is_closed
    assert client.is_closed
    client.aclose.assert_awaited_once()


async def test_aclose_is_idempotent():
    bridge = LLMCookieBridge.create("gemini", transport=httpx.MockTransport(lambda request: httpx.Response(200)))
    client = bridge.provider.client
    client.aclose = AsyncMock(wraps=client.aclose)
    await bridge.aclose()
    await bridge.aclose()
    assert client.is_closed
    client.aclose.assert_awaited_once()


async def test_delegation_and_early_stream_close():
    class Provider:
        refresh = AsyncMock()
        chat = AsyncMock(return_value=ChatResponse(provider="fake", text="answer"))
        closed = False

        async def stream_chat(self, message, **kwargs):
            self.stream_args = (message, kwargs)
            try:
                yield ChatChunk(provider="fake", text="one", delta="one")
                yield ChatChunk(provider="fake", text="two", delta="two")
            finally:
                self.closed = True

    provider = Provider()
    bridge = LLMCookieBridge(provider)
    await bridge.refresh(force=True)
    await bridge.refresh(force=False)
    assert provider.refresh.await_args_list == [((), {"force": True}), ((), {"force": False})]
    response = await bridge.chat("question", model="test")
    assert response is provider.chat.return_value
    provider.chat.assert_awaited_once_with("question", model="test")
    chunks = [chunk.text async for chunk in bridge.stream("all")]
    assert chunks == ["one", "two"]
    provider.closed = False
    stream = bridge.stream("question", model="test")
    async for chunk in stream:
        assert chunk.text == "one"
        break
    await stream.aclose()
    assert provider.stream_args == ("question", {"model": "test"})
    assert provider.closed


async def test_create_forwards_constructor_arguments(monkeypatch):
    captured = {}

    class Provider:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(_PROVIDERS, "gemini", Provider)
    cookies = {"session": "value"}
    headers = {"x-test": "value"}
    transport = httpx.MockTransport(lambda request: httpx.Response(200))
    bridge = LLMCookieBridge.create(
        "gemini", cookies=cookies, cookie_header="other=value", headers=headers,
        timeout=12.5, transport=transport, custom_option="test",
    )
    assert isinstance(bridge.provider, Provider)
    assert captured["cookies"] is cookies
    assert captured["cookie_header"] == "other=value"
    assert captured["headers"] is headers
    assert captured["timeout"] == 12.5
    assert captured["transport"] is transport
    assert captured["custom_option"] == "test"
