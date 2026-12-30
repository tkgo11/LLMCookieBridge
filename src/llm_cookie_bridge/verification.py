from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from datetime import timezone
from email.utils import parsedate_to_datetime
from enum import StrEnum

import httpx

from .exceptions import BridgeError


class VerificationFailure(StrEnum):
    EXPIRED_COOKIE = "expired_cookie"
    ACCESS_CHALLENGE = "access_challenge"
    RATE_LIMITED = "rate_limited"
    NETWORK_ERROR = "network_error"
    PROVIDER_CHANGED = "provider_changed"
    UNEXPECTED_RESPONSE = "unexpected_response"


class VerificationError(BridgeError):
    """A failed provider session verification, with a machine-readable reason."""

    def __init__(
        self,
        provider: str,
        failure: VerificationFailure,
        message: str,
        *,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.failure = failure
        self.status_code = status_code


def classify_status(status: int) -> VerificationFailure | None:
    if 200 <= status < 300:
        return None
    if status in {401, 403}:
        return VerificationFailure.EXPIRED_COOKIE
    if status == 429:
        return VerificationFailure.RATE_LIMITED
    if status in {408, 500, 502, 503, 504}:
        return VerificationFailure.NETWORK_ERROR
    if status in {404, 405, 410}:
        return VerificationFailure.PROVIDER_CHANGED
    return VerificationFailure.UNEXPECTED_RESPONSE


def classify_request_error(error: httpx.RequestError) -> VerificationFailure:
    if isinstance(
        error,
        (httpx.DecodingError, httpx.LocalProtocolError, httpx.TooManyRedirects, httpx.UnsupportedProtocol),
    ):
        return VerificationFailure.UNEXPECTED_RESPONSE
    return VerificationFailure.NETWORK_ERROR


class Verifier:
    """Run a read-only verification probe using the provider's HTTP session."""

    MAX_ATTEMPTS = 4
    INITIAL_BACKOFF = 0.5
    MAX_BACKOFF = 2.0

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        timeout: float,
        clock: Callable[[], float] = time.time,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self._client = client
        self._timeout = timeout
        self._clock = clock
        self._sleep = sleeper
        self._jitter = jitter

    async def get(
        self,
        provider: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        accept_redirect: bool = False,
    ) -> httpx.Response:
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            retry_after = None
            cause = None
            try:
                response = await self._client.get(path, headers=headers, timeout=self._timeout)
            except httpx.RequestError as exc:
                cause = exc
                failure = classify_request_error(exc)
                error = VerificationError(provider, failure, f"{provider} verification request failed")
            else:
                status = response.status_code
                if response.headers.get("cf-mitigated", "").lower() == "challenge":
                    raise VerificationError(
                        provider, VerificationFailure.ACCESS_CHALLENGE,
                        f"{provider} verification encountered an access challenge",
                        status_code=status,
                    )
                failure = classify_status(status)
                if failure is None or (accept_redirect and response.is_redirect):
                    return response
                error = VerificationError(
                    provider,
                    failure,
                    f"{provider} verification returned HTTP {status}",
                    status_code=status,
                )
                if status in {429, 503}:
                    retry_after = self._retry_after(response.headers.get("Retry-After"))

            if (
                attempt == self.MAX_ATTEMPTS
                or failure not in {VerificationFailure.RATE_LIMITED, VerificationFailure.NETWORK_ERROR}
                or (retry_after is not None and retry_after > self.MAX_BACKOFF)
            ):
                raise error from cause

            backoff = min(self.INITIAL_BACKOFF * 2 ** (attempt - 1), self.MAX_BACKOFF)
            # Equal jitter spreads retries while retaining at least half the backoff.
            delay = backoff * (0.5 + 0.5 * self._jitter())
            await self._sleep(max(delay, retry_after or 0.0))

        raise AssertionError("verification retry loop did not terminate")

    def _retry_after(self, value: str | None) -> float | None:
        if not value:
            return None
        if value.isascii() and value.isdecimal():
            return float(value)
        try:
            timestamp = parsedate_to_datetime(value)
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)
            return max(0.0, timestamp.timestamp() - self._clock())
        except (ValueError, OverflowError, OSError):
            return None
