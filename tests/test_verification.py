from __future__ import annotations

from datetime import datetime, timezone

import httpx
import pytest

from llm_cookie_bridge import (
    AuthenticationError,
    LLMCookieBridge,
    VerificationError,
    VerificationFailure,
)
from llm_cookie_bridge.verification import Verifier


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now
        self.delays: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.delays.append(delay)
        self.now += delay


@pytest.mark.parametrize(
    ("status", "failure", "retry"),
    [
        (401, VerificationFailure.EXPIRED_COOKIE, False),
        (403, VerificationFailure.EXPIRED_COOKIE, False),
        (429, VerificationFailure.RATE_LIMITED, True),
        (408, VerificationFailure.NETWORK_ERROR, True),
        (500, VerificationFailure.NETWORK_ERROR, True),
        (502, VerificationFailure.NETWORK_ERROR, True),
        (503, VerificationFailure.NETWORK_ERROR, True),
        (504, VerificationFailure.NETWORK_ERROR, True),
        (404, VerificationFailure.PROVIDER_CHANGED, False),
        (405, VerificationFailure.PROVIDER_CHANGED, False),
        (410, VerificationFailure.PROVIDER_CHANGED, False),
        (302, VerificationFailure.UNEXPECTED_RESPONSE, False),
        (400, VerificationFailure.UNEXPECTED_RESPONSE, False),
        (501, VerificationFailure.UNEXPECTED_RESPONSE, False),
    ],
)
async def test_verification_classifies_http_failures(
    status: int, failure: VerificationFailure, retry: bool
) -> None:
    clock = FakeClock()
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, text="private response body")

    async with httpx.AsyncClient(
        base_url="https://provider.test", transport=httpx.MockTransport(handler)
    ) as client:
        verifier = Verifier(client, timeout=1.0, clock=clock, sleeper=clock.sleep, jitter=lambda: 0.0)
        with pytest.raises(VerificationError) as caught:
            await verifier.get("provider", "/session")

    assert caught.value.provider == "provider"
    assert caught.value.failure is failure
    assert caught.value.status_code == status
    assert "private response body" not in str(caught.value)
    attempts = Verifier.MAX_ATTEMPTS if retry else 1
    assert len(requests) == attempts
    assert len(clock.delays) == attempts - 1


@pytest.mark.parametrize(
    ("error_type", "failure", "retry"),
    [
        (httpx.ConnectError, VerificationFailure.NETWORK_ERROR, True),
        (httpx.ReadTimeout, VerificationFailure.NETWORK_ERROR, True),
        (httpx.DecodingError, VerificationFailure.UNEXPECTED_RESPONSE, False),
        (httpx.TooManyRedirects, VerificationFailure.UNEXPECTED_RESPONSE, False),
    ],
)
async def test_verification_classifies_request_failures(
    error_type: type[httpx.RequestError], failure: VerificationFailure, retry: bool
) -> None:
    clock = FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        raise error_type("transport failure", request=request)

    async with httpx.AsyncClient(
        base_url="https://provider.test", transport=httpx.MockTransport(handler)
    ) as client:
        verifier = Verifier(client, timeout=1.0, clock=clock, sleeper=clock.sleep, jitter=lambda: 0.0)
        with pytest.raises(VerificationError) as caught:
            await verifier.get("provider", "/session")

    assert isinstance(caught.value.__cause__, error_type)
    assert caught.value.status_code is None
    assert caught.value.failure is failure
    assert len(clock.delays) == (Verifier.MAX_ATTEMPTS - 1 if retry else 0)


async def test_verification_retries_with_capped_jitter_and_explicit_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock()
    samples = iter([0.0, 0.5, 1.0])
    statuses = iter([503, 502, 429, 200])
    attempt_times: list[float] = []
    monkeypatch.setattr(Verifier, "MAX_BACKOFF", 1.25)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/session"
        assert request.extensions["timeout"] == {
            "connect": 3.5,
            "read": 3.5,
            "write": 3.5,
            "pool": 3.5,
        }
        attempt_times.append(clock())
        return httpx.Response(next(statuses), json={"ready": True})

    async with httpx.AsyncClient(
        base_url="https://provider.test", transport=httpx.MockTransport(handler)
    ) as client:
        verifier = Verifier(
            client, timeout=3.5, clock=clock, sleeper=clock.sleep, jitter=lambda: next(samples)
        )
        response = await verifier.get("provider", "/session")

    assert response.status_code == 200
    assert clock.delays == [0.25, 0.75, 1.25]
    assert attempt_times == [0.0, 0.25, 1.0, 2.25]


@pytest.mark.parametrize(
    ("retry_after", "expected_delay"),
    [
        ("2", 2.0),
        ("Tue, 01 Jan 2030 00:00:01 GMT", 1.0),
        ("Mon, 31 Dec 2029 23:59:59 GMT", 0.25),
        ("invalid", 0.25),
        ("30", None),
    ],
)
async def test_verification_honors_retry_after_within_backoff_cap(
    retry_after: str, expected_delay: float | None
) -> None:
    clock = FakeClock(datetime(2030, 1, 1, tzinfo=timezone.utc).timestamp())
    responses = iter(
        [httpx.Response(429, headers={"Retry-After": retry_after}), httpx.Response(204)]
    )

    async with httpx.AsyncClient(
        base_url="https://provider.test",
        transport=httpx.MockTransport(lambda request: next(responses)),
    ) as client:
        verifier = Verifier(client, timeout=1.0, clock=clock, sleeper=clock.sleep, jitter=lambda: 0.0)
        if expected_delay is None:
            with pytest.raises(VerificationError) as caught:
                await verifier.get("provider", "/session")
            assert caught.value.failure is VerificationFailure.RATE_LIMITED
            assert next(responses).status_code == 204
            assert clock.delays == []
        else:
            assert (await verifier.get("provider", "/session")).status_code == 204
            assert clock.delays == [expected_delay]


async def test_legacy_cookie_precheck_uses_verification_contract_without_probe() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Unexpected probe for legacy adapter: {request.url}")

    bridge = LLMCookieBridge.create("abacus", transport=httpx.MockTransport(handler))
    async with bridge:
        with pytest.raises(VerificationError) as caught:
            await bridge.verify()
        assert caught.value.provider == "abacus"
        assert caught.value.failure is VerificationFailure.EXPIRED_COOKIE
        assert caught.value.status_code is None

        with pytest.raises(AuthenticationError, match="Abacus requires session cookies"):
            await bridge.refresh()
