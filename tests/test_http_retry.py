from __future__ import annotations

from llm_cookie_bridge.redaction import redact

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import httpx
import pytest

from llm_cookie_bridge import LLMCookieBridge, ProviderResponseError
from llm_cookie_bridge.providers import base
from llm_cookie_bridge.providers.base import BaseProvider


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(base.asyncio, "sleep", record_sleep)
    return delays


@pytest.fixture(params=["request", "stream_request"])
def request_mode(request: pytest.FixtureRequest) -> str:
    return request.param


async def send(provider: BaseProvider, request_mode: str, **kwargs: Any) -> httpx.Response:
    if request_mode == "request":
        return await provider.request("POST", "/chat", **kwargs)
    async with provider.stream_request("POST", "/chat", **kwargs) as response:
        await response.aread()
        return response


@pytest.fixture
def mock_bridge():
    def create(responses: list[httpx.Response], **options: Any):
        requests: list[httpx.Request] = []
        pending = iter(responses)

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return next(pending)

        bridge = LLMCookieBridge.create("duckai", transport=httpx.MockTransport(handler), **options)
        return bridge, requests

    return create


def error_statuses(*statuses: int) -> list[httpx.Response]:
    return [httpx.Response(status) for status in statuses]


async def test_retries_429_then_returns_success(request_mode, mock_bridge, monkeypatch):
    rate_limited = httpx.Response(429, stream=httpx.ByteStream(b"retry later"))
    sleeps = []

    async def record_sleep(delay: float) -> None:
        assert rate_limited.is_closed
        sleeps.append(delay)

    monkeypatch.setattr(base.asyncio, "sleep", record_sleep)
    bridge, requests = mock_bridge([rate_limited, httpx.Response(200, text="ok")])
    async with bridge:
        response = await send(bridge.provider, request_mode, content=b"chat")

    assert response.status_code == 200
    assert response.text == "ok"
    assert [request.content for request in requests] == [b"chat", b"chat"]
    assert len(sleeps) == 1


@pytest.mark.parametrize("status", [500, 502, 503, 504])
async def test_attempt_limit_preserves_last_error(status, request_mode, sleeps, mock_bridge):
    responses = [
        httpx.Response(code, text=f"{i}:" + "x" * 600)
        for i, code in enumerate([status, status, 429, status])
    ]
    bridge, requests = mock_bridge(
        responses, retry_max_attempts=4, retry_base_delay=0.5, retry_max_delay=1.5, retry_jitter=0
    )
    async with bridge:
        with pytest.raises(ProviderResponseError) as caught:
            await send(bridge.provider, request_mode)

    assert (caught.value.provider, caught.value.status_code) == ("duckai", status)
    assert caught.value.message == redact("3:" + "x" * 498)
    assert len(requests) == 4
    assert sleeps == [0.5, 1.0, 1.5]


@pytest.mark.parametrize("status", [400, 404, 409, 501, 505])
async def test_other_statuses_are_not_retried(status, request_mode, sleeps, mock_bridge):
    bridge, requests = mock_bridge(error_statuses(status))
    async with bridge:
        with pytest.raises(ProviderResponseError) as caught:
            await send(bridge.provider, request_mode)

    assert caught.value.status_code == status
    assert len(requests) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("header", "delay"),
    [("2", 2.0), ("http-date", 3.0), ("past-date", 0.0), ("invalid", 0.5)],
)
async def test_retry_after(header, delay, request_mode, sleeps, mock_bridge, monkeypatch):
    now = datetime(2026, 1, 1, tzinfo=UTC)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(base, "datetime", FixedClock)
    if header in {"http-date", "past-date"}:
        offset = 3 if header == "http-date" else -3
        header = format_datetime(now + timedelta(seconds=offset), usegmt=True)
    bridge, requests = mock_bridge(
        [httpx.Response(429, headers={"Retry-After": header}), httpx.Response(200)],
        retry_max_delay=4,
        retry_jitter=0,
    )
    async with bridge:
        assert (await send(bridge.provider, request_mode)).status_code == 200

    assert len(requests) == 2
    assert sleeps == [pytest.approx(delay)]
    assert 0 <= sleeps[0] <= 4


@pytest.mark.parametrize("header", ["11", "9" * 5000])
async def test_retry_after_over_cap_returns_error(header, request_mode, sleeps, mock_bridge):
    bridge, requests = mock_bridge([httpx.Response(503, headers={"Retry-After": header})])
    async with bridge:
        with pytest.raises(ProviderResponseError) as caught:
            await send(bridge.provider, request_mode)

    assert caught.value.status_code == 503
    assert len(requests) == 1
    assert sleeps == []


@pytest.mark.parametrize(("fraction", "expected"), [(0.0, [0.5, 1.0]), (1.0, [0.9, 1.2])])
async def test_jitter_stays_inside_delay_cap(
    fraction, expected, request_mode, sleeps, mock_bridge, monkeypatch
):
    jitter_ranges = []

    def choose_jitter(low, high):
        jitter_ranges.append((low, high))
        return low + fraction * (high - low)

    monkeypatch.setattr(base, "uniform", choose_jitter)
    bridge, requests = mock_bridge(
        error_statuses(502, 502, 200), retry_max_delay=1.2, retry_jitter=0.4
    )
    async with bridge:
        assert (await send(bridge.provider, request_mode)).status_code == 200

    assert len(requests) == 3
    assert sleeps == pytest.approx(expected)
    assert jitter_ranges[0] == (0.0, 0.4)
    assert jitter_ranges[1] == pytest.approx((0.0, 0.2))


async def test_one_attempt_disables_transient_retries(request_mode, sleeps, mock_bridge):
    bridge, requests = mock_bridge(error_statuses(500), retry_max_attempts=1)
    async with bridge:
        with pytest.raises(ProviderResponseError):
            await send(bridge.provider, request_mode)

    assert len(requests) == 1
    assert sleeps == []


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("final_status", [200, 403])
async def test_auth_recovery_uses_separate_budget(
    status, final_status, request_mode, sleeps, mock_bridge
):
    callbacks = []

    def refresh_callback(provider_name):
        callbacks.append(provider_name)
        return {"session": "renewed"}

    bridge, requests = mock_bridge(
        [
            httpx.Response(503),
            httpx.Response(status),
            httpx.Response(200, headers={"x-vqd-4": "renewed"}),
            httpx.Response(final_status),
        ],
        retry_max_attempts=2,
        retry_jitter=0,
        refresh_callback=refresh_callback,
    )
    async with bridge:
        if final_status == 200:
            assert (await send(bridge.provider, request_mode)).status_code == 200
        else:
            with pytest.raises(ProviderResponseError) as caught:
                await send(bridge.provider, request_mode)
            assert caught.value.status_code == final_status

    assert callbacks == ["duckai"]
    assert [request.url.path for request in requests] == [
        "/chat", "/chat", "/duckchat/v1/status", "/chat"
    ]
    assert requests[-1].headers["cookie"] == "session=renewed"
    assert sleeps == [0.5]


async def test_auth_recovery_can_be_disabled(request_mode, sleeps, mock_bridge):
    bridge, requests = mock_bridge(error_statuses(401))
    async with bridge:
        with pytest.raises(ProviderResponseError) as caught:
            await send(bridge.provider, request_mode, retry_on_auth=False)

    assert caught.value.status_code == 401
    assert len(requests) == 1
    assert sleeps == []


async def test_one_shot_upload_is_not_replayed(request_mode, sleeps, mock_bridge):
    async def upload() -> AsyncIterator[bytes]:
        yield b"chat"

    bridge, requests = mock_bridge(error_statuses(503))
    async with bridge:
        with pytest.raises(ProviderResponseError) as caught:
            await send(bridge.provider, request_mode, content=upload())

    assert caught.value.status_code == 503
    assert len(requests) == 1
    assert sleeps == []


async def test_stream_read_failure_surfaces_without_restarting(sleeps, mock_bridge):
    failure = httpx.ReadError("interrupted")

    class InterruptedBody(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"first chunk"
            raise failure

        async def aclose(self) -> None:
            self.closed = True

    body = InterruptedBody()
    bridge, requests = mock_bridge([httpx.Response(200, stream=body)])
    async with bridge:
        with pytest.raises(httpx.ReadError) as caught:
            async with bridge.provider.stream_request("POST", "/chat") as response:
                chunks = response.aiter_bytes()
                assert await anext(chunks) == b"first chunk"
                await anext(chunks)

    assert caught.value is not failure
    assert "interrupted" not in str(caught.value)
    assert body.closed
    assert len(requests) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("retry_max_attempts", 0),
        ("retry_max_attempts", 1.5),
        ("retry_max_attempts", True),
        ("retry_base_delay", -1),
        ("retry_max_delay", float("inf")),
        ("retry_jitter", float("nan")),
    ],
)
def test_invalid_retry_options(option, value):
    with pytest.raises(ValueError, match=option):
        LLMCookieBridge.create("duckai", **{option: value})
