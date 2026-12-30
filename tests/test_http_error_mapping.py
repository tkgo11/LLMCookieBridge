from __future__ import annotations

from llm_cookie_bridge.redaction import redact

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from llm_cookie_bridge.exceptions import AuthenticationError, ProviderResponseError
from llm_cookie_bridge.providers.base import BaseProvider
from llm_cookie_bridge.types import ChatChunk


class TestProvider(BaseProvider):
    __test__ = False
    provider_name = "test-provider"
    default_base_url = "https://example.test"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.recoveries = 0
        self.recovery_error = False

    async def refresh(self, force: bool = False) -> None:
        assert force
        self.recoveries += 1
        if self.recovery_error:
            raise AuthenticationError("recovery failed")
        self._auth_state["refreshed"] = True

    async def stream_chat(self, message: str, **kwargs: Any) -> AsyncIterator[ChatChunk]:
        if False:
            yield  # pragma: no cover


class TrackingStream(httpx.AsyncByteStream):
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.body

    async def aclose(self) -> None:
        self.closed = True


async def perform(provider: TestProvider, streaming: bool, **kwargs: Any) -> httpx.Response:
    if streaming:
        async with provider.stream_request("GET", "/test", **kwargs) as response:
            await response.aread()
            return response
    return await provider.request("GET", "/test", **kwargs)


@pytest.mark.parametrize("streaming", [False, True], ids=["request", "stream"])
@pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 422, 429, 500, 502, 503])
async def test_error_statuses_and_retry_limit(streaming: bool, status: int) -> None:
    streams: list[TrackingStream] = []
    calls: list[httpx.Request] = []
    body = b"error-" + b"x" * 600 + b"SECRET-AFTER-CAP"

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        stream = TrackingStream(body)
        streams.append(stream)
        return httpx.Response(status, stream=stream)

    # Disable transient retries so this contract pins status mapping and auth recovery only;
    # bounded retries for 429/5xx are covered by tests/test_http_retry.py.
    async with TestProvider(transport=httpx.MockTransport(handler), retry_max_attempts=1) as provider:
        with pytest.raises(ProviderResponseError) as caught:
            await perform(provider, streaming)
        error = caught.value
        assert error.provider == "test-provider"
        assert error.status_code == status
        assert error.message == redact(body.decode()[:500])
        assert str(error) == f"test-provider returned HTTP {status}: {error.message}"
        assert "SECRET-AFTER-CAP" not in str(error)
        assert provider.recoveries == (1 if status in (401, 403) else 0)
        assert len(calls) == (2 if status in (401, 403) else 1)
        assert all(stream.closed for stream in streams)


@pytest.mark.parametrize("streaming", [False, True], ids=["request", "stream"])
@pytest.mark.parametrize("status", [401, 403])
async def test_auth_retry_can_succeed(streaming: bool, status: int) -> None:
    calls = 0
    streams: list[TrackingStream] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        stream = TrackingStream(b"expired" if calls == 1 else b"success")
        streams.append(stream)
        return httpx.Response(status if calls == 1 else 200, stream=stream)

    async with TestProvider(transport=httpx.MockTransport(handler)) as provider:
        response = await perform(provider, streaming)
        assert response.status_code == 200
        assert response.content == b"success"
        assert provider.recoveries == 1
        assert calls == 2
        assert all(stream.closed for stream in streams)


@pytest.mark.parametrize("streaming", [False, True], ids=["request", "stream"])
@pytest.mark.parametrize("status", [401, 403])
async def test_auth_retry_disabled(streaming: bool, status: int) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, content=b"expired")

    async with TestProvider(transport=httpx.MockTransport(handler)) as provider:
        with pytest.raises(ProviderResponseError) as caught:
            await perform(provider, streaming, retry_on_auth=False)
        assert caught.value.status_code == status
        assert provider.recoveries == 0
        assert calls == 1


@pytest.mark.parametrize("streaming", [False, True], ids=["request", "stream"])
async def test_recovery_failure_propagates_without_retry(streaming: bool) -> None:
    calls = 0
    stream = TrackingStream(b"expired")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, stream=stream)

    async with TestProvider(transport=httpx.MockTransport(handler)) as provider:
        provider.recovery_error = True
        with pytest.raises(AuthenticationError, match="recovery failed"):
            await perform(provider, streaming)
        assert calls == 1
        assert provider.recoveries == 1
        assert stream.closed


@pytest.mark.parametrize("streaming", [False, True], ids=["request", "stream"])
@pytest.mark.parametrize("after_auth_retry", [False, True], ids=["initial", "retry"])
@pytest.mark.parametrize("body,headers,expected", [
    (b"bad\xffdata", {}, "bad\ufffddata"),
    (b"caf\xe9", {"content-type": "text/plain; charset=iso-8859-1"}, "caf\u00e9"),
])
async def test_error_body_decoding(
    streaming: bool, after_auth_retry: bool, body: bytes, headers: dict[str, str], expected: str
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if after_auth_retry and calls == 1:
            return httpx.Response(401, content=b"expired")
        return httpx.Response(400, content=body, headers=headers)

    async with TestProvider(transport=httpx.MockTransport(handler)) as provider:
        with pytest.raises(ProviderResponseError) as caught:
            await perform(provider, streaming)
        assert caught.value.message == redact(expected)


@pytest.mark.parametrize("status", [200, 201, 204])
async def test_stream_yields_success_and_closes_on_exit(status: int) -> None:
    stream = TrackingStream(b"response")
    async with TestProvider(transport=httpx.MockTransport(lambda request: httpx.Response(status, stream=stream))) as provider:
        async with provider.stream_request("GET", "/test") as response:
            assert response.status_code == status
            assert not stream.closed
            assert await response.aread() == b"response"
        assert stream.closed
