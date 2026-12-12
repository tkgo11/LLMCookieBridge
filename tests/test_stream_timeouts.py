import asyncio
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
    return LLMCookieBridge.create("openrouter", auth_token="test", timeout=timeout, transport=transport)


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
