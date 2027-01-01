from __future__ import annotations

import httpx
import pytest

from llm_cookie_bridge import LLMCookieBridge, ProviderResponseError
from llm_cookie_bridge.providers import base


@pytest.mark.parametrize("mode", ["request", "stream_request"])
@pytest.mark.parametrize("method", ["POST", "post", "PATCH", "CUSTOM"])
@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
async def test_non_idempotent_methods_do_not_retry_transient_errors(mode, method, status, monkeypatch):
    calls = []
    sleeps = []

    async def sleep(delay):
        sleeps.append(delay)

    def handler(request):
        calls.append(request)
        return httpx.Response(status, text="failed", headers={"Retry-After": "1"})

    monkeypatch.setattr(base.asyncio, "sleep", sleep)
    bridge = LLMCookieBridge.create("duckai", transport=httpx.MockTransport(handler))
    async with bridge:
        with pytest.raises(ProviderResponseError) as caught:
            if mode == "request":
                await bridge.provider.request(method, "/chat", json={"message": "hello"})
            else:
                async with bridge.provider.stream_request(method, "/chat", json={"message": "hello"}):
                    pass
    assert caught.value.status_code == status
    assert len(calls) == 1
    assert sleeps == []


@pytest.mark.parametrize("mode", ["request", "stream_request"])
@pytest.mark.parametrize("method", ["GET", "head", "OPTIONS", "TRACE", "PUT", "DELETE"])
async def test_idempotent_methods_retry_replayable_bodies(mode, method, monkeypatch):
    calls = []
    sleeps = []

    async def sleep(delay):
        sleeps.append(delay)

    def handler(request):
        calls.append(request)
        return httpx.Response(503 if len(calls) == 1 else 200)

    monkeypatch.setattr(base.asyncio, "sleep", sleep)
    bridge = LLMCookieBridge.create("duckai", transport=httpx.MockTransport(handler), retry_jitter=0)
    async with bridge:
        if mode == "request":
            response = await bridge.provider.request(method, "/resource", content=b"body")
        else:
            async with bridge.provider.stream_request(method, "/resource", content=b"body") as response:
                await response.aread()
    assert response.status_code == 200
    assert [request.content for request in calls] == [b"body", b"body"]
    assert sleeps == [0.5]


@pytest.mark.parametrize("mode", ["request", "stream_request"])
@pytest.mark.parametrize("status", [401, 403])
async def test_post_auth_recovery_is_preserved(mode, status):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(status)
        if request.url.path == "/duckchat/v1/status":
            return httpx.Response(200, headers={"x-vqd-4": "renewed"})
        return httpx.Response(200)

    bridge = LLMCookieBridge.create(
        "duckai", transport=httpx.MockTransport(handler), retry_max_attempts=1,
        refresh_callback=lambda _: {"session": "renewed"},
    )
    async with bridge:
        if mode == "request":
            response = await bridge.provider.request("POST", "/chat", json={"message": "hello"})
        else:
            async with bridge.provider.stream_request("POST", "/chat", json={"message": "hello"}) as response:
                await response.aread()
    assert response.status_code == 200
    assert [request.url.path for request in calls] == ["/chat", "/duckchat/v1/status", "/chat"]
    assert calls[-1].headers["cookie"] == "session=renewed"


async def test_you_chat_get_does_not_retry(monkeypatch):
    calls = []
    sleeps = []

    async def sleep(delay):
        sleeps.append(delay)

    def handler(request):
        calls.append(request)
        return httpx.Response(503 if request.url.path == "/api/streamingSearch" else 200)

    monkeypatch.setattr(base.asyncio, "sleep", sleep)
    bridge = LLMCookieBridge.create("you", transport=httpx.MockTransport(handler))
    async with bridge:
        with pytest.raises(ProviderResponseError) as caught:
            await bridge.chat("hello")
    assert caught.value.status_code == 503
    assert sum(request.url.path == "/api/streamingSearch" for request in calls) == 1
    assert sleeps == []
