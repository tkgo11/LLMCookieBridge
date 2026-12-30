import asyncio
import gzip
import json
import time
from contextlib import aclosing

import httpx
import pytest

from llm_cookie_bridge import BridgeError, LLMCookieBridge


class StallingStream(httpx.AsyncByteStream):
    def __init__(self, deltas, *, error=None):
        self.deltas = deltas
        self.error = error
        self.closes = 0

    async def __aiter__(self):
        for delta in self.deltas:
            payload = {"choices": [{"delta": {"content": delta}}]}
            yield f"data: {json.dumps(payload)}\n\n".encode()
        if self.error:
            raise self.error
        await asyncio.Event().wait()

    async def aclose(self):
        self.closes += 1


def bridge_for(stream, timeout=0.05):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=stream))
    return LLMCookieBridge.create("openrouter", auth_token="test", timeout=timeout, idle_timeout=timeout, transport=transport)


@pytest.mark.parametrize("count", [0, 2])
async def test_stall_raises_bounded_provider_error_after_partial_output(count):
    stream = StallingStream([str(i) for i in range(count)])
    received = []
    started = time.monotonic()
    async with bridge_for(stream) as bridge:
        with pytest.raises(BridgeError, match=r"openrouter.*after .* seconds"):
            async for chunk in bridge.stream("hello"):
                received.append(chunk.delta)
    assert received == [str(i) for i in range(count)]
    assert time.monotonic() - started < 1
    assert stream.closes == 1


async def test_close_after_break_releases_response_once():
    stream = StallingStream(["one", "two", "three"])
    async with bridge_for(stream) as bridge:
        async with aclosing(bridge.stream("hello")) as chunks:
            received = []
            async for chunk in chunks:
                received.append(chunk.delta)
                if len(received) == 2:
                    break
        assert stream.closes == 1
    assert received == ["one", "two"]
    assert stream.closes == 1


async def test_transport_timeout_does_not_replay_partial_output():
    stream = StallingStream(["one", "two"], error=httpx.ReadTimeout("stalled"))
    received = []
    async with bridge_for(stream) as bridge:
        with pytest.raises(BridgeError, match="openrouter.*seconds"):
            async for chunk in bridge.stream("hello"):
                received.append(chunk.delta)
    assert received == ["one", "two"]
    assert stream.closes == 1


def test_idle_timeout_precedence(monkeypatch):
    from llm_cookie_bridge.sse import DEFAULT_IDLE_TIMEOUT, IDLE_TIMEOUT_ENV

    monkeypatch.delenv(IDLE_TIMEOUT_ENV, raising=False)
    assert LLMCookieBridge.create("openrouter").provider.idle_timeout == DEFAULT_IDLE_TIMEOUT
    monkeypatch.setenv(IDLE_TIMEOUT_ENV, "7.5")
    assert LLMCookieBridge.create("openrouter").provider.idle_timeout == 7.5
    assert LLMCookieBridge.create("openrouter", idle_timeout=2).provider.idle_timeout == 2


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_explicit_idle_timeout(value):
    with pytest.raises(ValueError, match="idle_timeout"):
        LLMCookieBridge.create("openrouter", idle_timeout=value)


@pytest.mark.parametrize("value", ["0", "-1", "bad"])
def test_invalid_environment_idle_timeout(monkeypatch, value):
    from llm_cookie_bridge.sse import IDLE_TIMEOUT_ENV

    monkeypatch.setenv(IDLE_TIMEOUT_ENV, value)
    with pytest.raises(ValueError, match="idle_timeout"):
        LLMCookieBridge.create("openrouter")
    assert LLMCookieBridge.create("openrouter", idle_timeout=1).provider.idle_timeout == 1


class TimedBytes(httpx.AsyncByteStream):
    def __init__(self, delays_and_bytes):
        self.delays_and_bytes = delays_and_bytes
        self.closes = 0

    async def __aiter__(self):
        for delay, data in self.delays_and_bytes:
            await asyncio.sleep(delay)
            yield data

    async def aclose(self):
        self.closes += 1


async def test_trickle_resets_idle_timeout_before_line_is_complete():
    data = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
    stream = TimedBytes([(0.005, bytes([b])) for b in data])
    async with bridge_for(stream, timeout=0.05) as bridge:
        chunks = [chunk async for chunk in bridge.stream("hello")]
    assert [chunk.delta for chunk in chunks] == ["ok", ""]
    assert stream.closes == 1


async def test_compressed_trickle_resets_timeout_before_decoding_lines():
    data = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
    compressed = gzip.compress(data, mtime=0)
    # The gzip header alone requires multiple reads before any decoded output.
    stream = TimedBytes([(0.005, bytes([byte])) for byte in compressed])
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=stream)
    )
    started = time.monotonic()
    async with LLMCookieBridge.create(
        "openrouter", auth_token="test", idle_timeout=0.05, transport=transport
    ) as bridge:
        chunks = [chunk async for chunk in bridge.stream("hello")]
    assert time.monotonic() - started > 0.05
    assert [chunk.delta for chunk in chunks] == ["ok", ""]
    assert stream.closes == 1


async def test_stall_after_a_byte_exceeds_idle_timeout():
    stream = TimedBytes([(0, b'd'), (0.15, b'a')])
    async with bridge_for(stream, timeout=0.03) as bridge:
        with pytest.raises(BridgeError, match="openrouter.*seconds"):
            async for _ in bridge.stream("hello"):
                pass
    assert stream.closes == 1


async def test_idle_timeout_only_overrides_streaming_read_timeout():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"ok": True})

    async with LLMCookieBridge.create(
        "openrouter",
        auth_token="test",
        timeout=12.0,
        idle_timeout=1.5,
        transport=httpx.MockTransport(handler),
    ) as bridge:
        await bridge.provider.request("GET", "/anything")
        async with bridge.provider.stream_request("GET", "/anything") as response:
            await response.aread()

    assert [request.extensions["timeout"]["read"] for request in seen] == [12.0, 1.5]
