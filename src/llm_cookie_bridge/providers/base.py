from __future__ import annotations

import asyncio
import copy
import enum
import functools
import random
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import isfinite
from random import uniform
from typing import Any, Self

import httpx

from .._http import SafeAsyncClient
from .._limits import DEFAULT_MAX_RESPONSE_BYTES, MAX_ERROR_SNIPPET_BYTES
from ..exceptions import AuthenticationError, ParseError, ProviderResponseError, RateLimitError
from ..sse import resolve_idle_timeout
from ..types import ChatChunk, ChatResponse
from ..utils import (
    maybe_await,
    merge_cookies,
    normalize_refresh_result,
    parse_cookie_header,
)
from ..verification import (
    VerificationError,
    VerificationFailure,
    Verifier,
    classify_request_error,
    classify_status,
)

RefreshCallback = Callable[[str], Awaitable[dict[str, str] | None] | dict[str, str] | None]

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)
RESERVED_HEADERS = {"authorization", "cookie", "host", "origin", "referer"}
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
_IDEMPOTENT_METHODS = {"GET", "HEAD", "OPTIONS", "TRACE", "PUT", "DELETE"}


class _RefreshClient(SafeAsyncClient):
    """Give the refresh task a private cookie jar while requests keep using the shared jar."""

    refresh_task: asyncio.Task[None] | None = None
    refresh_cookies: httpx.Cookies | None = None

    @property
    def cookies(self) -> httpx.Cookies:
        if self.refresh_cookies is not None and asyncio.current_task() is self.refresh_task:
            return self.refresh_cookies
        return self._cookies

    @cookies.setter
    def cookies(self, cookies: httpx.CookieTypes) -> None:
        self._cookies = httpx.Cookies(cookies)


def _cookie_map(cookies: httpx.Cookies) -> dict[tuple[str, str, str], Any]:
    return {(cookie.domain, cookie.path, cookie.name): cookie for cookie in cookies.jar}


def _copy_cookies(cookies: httpx.Cookies) -> httpx.Cookies:
    result = httpx.Cookies()
    for cookie in cookies.jar:
        result.jar.set_cookie(copy.deepcopy(cookie))
    return result


def _retry_after_seconds(value: str) -> float | None:
    value = value.strip()
    if value.isascii() and value.isdecimal():
        return float(value)
    try:
        retry_at = parsedate_to_datetime(value)
    except (ValueError, OverflowError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=UTC)
    return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())


def _validated_base_url(
    default_base_url: str,
    base_url: str | None,
    allow_custom_base_url: bool,
) -> str:
    if not base_url:
        return default_base_url
    if allow_custom_base_url:
        return base_url
    # urlsplit removes some control characters before parsing, so reject them first.
    from urllib.parse import urlsplit

    message = "Refusing custom base_url for authenticated provider: invalid or unexpected origin or path"
    if any(char.isspace() or ord(char) < 32 or 127 <= ord(char) <= 159 or char == "\\" for char in base_url):
        raise ValueError(message)
    try:
        expected = urlsplit(default_base_url)
        candidate = urlsplit(base_url)
        hostname = candidate.hostname
        port = candidate.port
        # Reject encoded hostnames and ambiguous authority spellings, including empty ports.
        authority = candidate.netloc
        host_part = authority.rsplit(":", 1)[0] if port is not None else authority
        if hostname and ":" in hostname:
            host_part = host_part.removeprefix("[").removesuffix("]")
        if (
            not expected.hostname
            or candidate.scheme != "https"
            or not hostname
            or hostname.endswith(".")
            or "%" in hostname
            or hostname.lower() != expected.hostname.lower()
            or candidate.username is not None
            or candidate.password is not None
            or port not in (None, 443)
            or host_part.lower() != hostname.lower()
            or "?" in base_url
            or "#" in base_url
            or ";" in candidate.path
            or candidate.path not in ("", expected.path, "/" if not expected.path else expected.path)
        ):
            raise ValueError(message)
    except ValueError as exc:
        raise ValueError(message) from exc
    return base_url


def _sanitize_headers(headers: dict[str, str] | None) -> dict[str, str]:
    sanitized = {"user-agent": DEFAULT_USER_AGENT}
    if not headers:
        return sanitized
    for key, value in headers.items():
        lower = key.lower()
        if lower in RESERVED_HEADERS:
            raise ValueError(f"Custom header '{key}' is reserved and cannot be overridden")
        sanitized[lower] = value
    return sanitized


class _RefreshMode(enum.IntEnum):
    IF_NEEDED = 0
    AUTHENTICATE = 1
    BOOTSTRAP = 2
    RECOVER = 3
    VERIFY = 4


def _serialized_verify(method):
    @functools.wraps(method)
    async def wrapper(self, force: bool = False) -> None:
        # Refresh invokes verification internally; do not wait on our own task.
        if asyncio.current_task() is self._refresh_task:
            await method(self, force=force)
        else:
            await self._run_auth_refresh(
                functools.partial(method, self, force=force), _RefreshMode.VERIFY
            )
    return wrapper


async def _read_bounded(response: httpx.Response, limit: int, *, truncate: bool) -> bytes:
    body = bytearray()
    async for chunk in response.aiter_bytes():
        remaining = limit - len(body)
        if len(chunk) > remaining:
            if not truncate:
                raise ParseError("Provider response exceeds byte limit")
            body.extend(chunk[:remaining])
            break
        body.extend(chunk)
        if truncate and len(body) == limit:
            break
    return bytes(body)


class BaseProvider(ABC):
    provider_name = "base"
    default_base_url = ""

    def __init__(
        self,
        *,
        cookies: dict[str, str] | None = None,
        cookie_header: str | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
        idle_timeout: float | None = None,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        refresh_callback: RefreshCallback | None = None,
        allow_custom_base_url: bool = False,
        follow_redirects: bool = False,
        verification_clock: Callable[[], float] = time.time,
        verification_sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
        verification_jitter: Callable[[], float] = random.random,
        retry_max_attempts: int = 3,
        retry_base_delay: float = 0.5,
        retry_max_delay: float = 10.0,
        retry_jitter: float = 0.25,
    ) -> None:
        if type(retry_max_attempts) is not int or retry_max_attempts < 1:
            raise ValueError("retry_max_attempts must be a positive integer")
        for name, delay in (
            ("retry_base_delay", retry_base_delay),
            ("retry_max_delay", retry_max_delay),
            ("retry_jitter", retry_jitter),
        ):
            if not isfinite(delay) or delay < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        self._retry_max_attempts = retry_max_attempts
        self._retry_base_delay = retry_base_delay
        self._retry_max_delay = retry_max_delay
        self._retry_jitter = retry_jitter
        self.base_url = _validated_base_url(
            self.default_base_url,
            base_url,
            allow_custom_base_url,
        )
        self.idle_timeout = resolve_idle_timeout(idle_timeout)
        self.refresh_callback = refresh_callback
        self._refresh_task: asyncio.Task[None] | None = None
        self._refresh_mode = _RefreshMode.IF_NEEDED
        self._shared_auth_state: dict[str, Any] = {}
        self._refresh_auth_state: dict[str, Any] | None = None
        self._closed = False
        self._conversation_id: str | None = None
        self._message_id: str | None = None
        merged_cookies = merge_cookies(parse_cookie_header(cookie_header), cookies)
        merged_headers = _sanitize_headers(headers)
        self._client = _RefreshClient(
            base_url=self.base_url,
            headers=merged_headers,
            cookies=merged_cookies,
            timeout=timeout,
            follow_redirects=follow_redirects,
            transport=transport,
        )
        self._verifier = Verifier(
            self._client,
            timeout=timeout,
            clock=verification_clock,
            sleeper=verification_sleeper,
            jitter=verification_jitter,
        )

    @property
    def _auth_state(self) -> dict[str, Any]:
        if self._refresh_auth_state is not None and asyncio.current_task() is self._refresh_task:
            return self._refresh_auth_state
        return self._shared_auth_state

    @property
    def client(self) -> httpx.AsyncClient:
        return self._client

    @property
    def cookies(self) -> dict[str, str]:
        return dict(self._client.cookies.items())

    async def close(self) -> None:
        self._closed = True
        task = self._refresh_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def _apply_refresh_callback(self) -> bool:
        if not self.refresh_callback:
            return False
        result = normalize_refresh_result(await maybe_await(self.refresh_callback(self.provider_name)))
        if result.cookie_header:
            self._client.cookies.update(parse_cookie_header(result.cookie_header))
        if result.cookies:
            self._client.cookies.update(result.cookies)
        if result.metadata:
            self._auth_state.update(result.metadata)
        return bool(result.cookie_header or result.cookies or result.metadata)

    async def ensure_authenticated(self, force: bool = False) -> None:
        if force or not self._auth_state:
            await self._run_auth_refresh(
                functools.partial(self._bootstrap_auth, force=force), _RefreshMode.BOOTSTRAP
            )
        elif self._refresh_task is not None:
            # A failed refresh may leave cached state behind. Force the fallback
            # bootstrap to validate it before accepting it or invoking the callback.
            await self._run_auth_refresh(
                functools.partial(self._bootstrap_auth, force=True), _RefreshMode.BOOTSTRAP
            )

    async def _bootstrap_auth(self, *, force: bool) -> None:
        try:
            await self.refresh(force=force)
        except AuthenticationError:
            if not await self._apply_refresh_callback():
                raise
            await self.refresh(force=True)

    async def _refresh_session(self, force: bool) -> None:
        mode = _RefreshMode.AUTHENTICATE if force or not self._auth_state else _RefreshMode.IF_NEEDED
        await self._run_auth_refresh(functools.partial(self.refresh, force=force), mode)

    async def _run_auth_refresh(
        self, refresh: Callable[[], Awaitable[None]], mode: _RefreshMode
    ) -> None:
        while True:
            if self._closed:
                raise RuntimeError("Provider is closed")
            task = self._refresh_task
            if task is None or task.done():
                break
            # Recovery needs the cookie callback, and a forced refresh cannot share a no-op.
            satisfies_request = (
                mode != _RefreshMode.VERIFY
                and self._refresh_mode != _RefreshMode.VERIFY
                and self._refresh_mode >= mode
            )
            success_satisfies = satisfies_request or (
                mode == _RefreshMode.BOOTSTRAP
                and self._refresh_mode == _RefreshMode.AUTHENTICATE
            )
            try:
                await asyncio.shield(task)
            except Exception:
                if satisfies_request:
                    raise
                # An insufficient refresh cannot determine the outcome of this request.
                continue
            if success_satisfies:
                return

        self._refresh_mode = mode
        task = self._refresh_task = asyncio.create_task(self._refresh_with_rollback(refresh))
        task.add_done_callback(self._finish_auth_refresh)
        # Cancelling a caller leaves the shared refresh running for other callers.
        await asyncio.shield(task)

    def _finish_auth_refresh(self, task: asyncio.Task[None]) -> None:
        if self._refresh_task is task:
            self._refresh_task = None
        if not task.cancelled():
            task.exception()  # Retrieve the error even if all callers were cancelled.

    async def _refresh_with_rollback(self, refresh: Callable[[], Awaitable[None]]) -> None:
        cookies = _copy_cookies(self._client.cookies)
        self._client.refresh_cookies = _copy_cookies(cookies)
        self._client.refresh_task = asyncio.current_task()
        auth_state = self._shared_auth_state.copy()
        self._refresh_auth_state = auth_state.copy()
        headers = self.client.headers.copy()
        try:
            await refresh()
        except BaseException:
            self.client.headers.clear()
            self.client.headers.update(headers)
            raise
        else:
            before = _cookie_map(cookies)
            after = _cookie_map(self._client.refresh_cookies)
            shared = self._client._cookies.jar
            for domain, path, name in before.keys() - after.keys():
                try:
                    shared.clear(domain, path, name)
                except KeyError:
                    pass
            for key, cookie in after.items():
                if key not in before or vars(before[key]) != vars(cookie):
                    shared.set_cookie(copy.deepcopy(cookie))
            # Commit only refresh-owned changes, preserving concurrent chat updates.
            for key in auth_state.keys() - self._refresh_auth_state.keys():
                self._shared_auth_state.pop(key, None)
            for key, value in self._refresh_auth_state.items():
                if key not in auth_state or auth_state[key] != value:
                    self._shared_auth_state[key] = value
        finally:
            self._client.refresh_cookies = None
            self._client.refresh_task = None
            self._refresh_auth_state = None

    @abstractmethod
    async def refresh(self, force: bool = False) -> None:
        raise NotImplementedError

    @_serialized_verify
    async def verify(self, force: bool = False) -> None:
        """Verify using the adapter's existing refresh capabilities."""
        status = None
        try:
            await self.refresh(force=force)
            return
        except AuthenticationError as exc:
            failure = VerificationFailure.EXPIRED_COOKIE
            cause: Exception = exc
        except RateLimitError as exc:
            failure = VerificationFailure.RATE_LIMITED
            cause = exc
        except ProviderResponseError as exc:
            status = exc.status_code
            failure = classify_status(status) or VerificationFailure.UNEXPECTED_RESPONSE
            cause = exc
        except httpx.RequestError as exc:
            failure = classify_request_error(exc)
            cause = exc
        except (ParseError, ValueError) as exc:
            failure = VerificationFailure.UNEXPECTED_RESPONSE
            cause = exc
        raise VerificationError(
            self.provider_name,
            failure,
            f"{self.provider_name} verification failed",
            status_code=status,
        ) from cause

    @abstractmethod
    def stream_chat(self, message: str, **kwargs: Any) -> AsyncIterator[ChatChunk]:
        raise NotImplementedError

    async def chat(self, message: str, **kwargs: Any) -> ChatResponse:
        latest_text = ""
        chunks: list[Any] = []
        conversation_id: str | None = None
        message_id: str | None = None
        metadata: dict[str, Any] = {}
        async for chunk in self.stream_chat(message, **kwargs):
            latest_text = chunk.text or latest_text
            conversation_id = chunk.conversation_id or conversation_id
            message_id = chunk.message_id or message_id
            metadata.update(chunk.metadata)
            chunks.append(chunk.raw if chunk.raw is not None else {"text": chunk.text, "done": chunk.done})
        return ChatResponse(
            provider=self.provider_name,
            text=latest_text,
            conversation_id=conversation_id,
            message_id=message_id,
            raw_events=chunks,
            metadata=metadata,
        )

    async def _recover_auth(self) -> None:
        await self._run_auth_refresh(self._refresh_after_rejection, _RefreshMode.RECOVER)

    async def _refresh_after_rejection(self) -> None:
        refreshed = await self._apply_refresh_callback()
        await self.refresh(force=True)
        if not self._auth_state and not refreshed:
            raise AuthenticationError(f"Unable to recover {self.provider_name} authentication")

    async def request(
        self,
        method: str,
        url: str,
        *,
        retry_on_auth: bool = True,
        retry_on_transient: bool = True,
        **kwargs: Any,
    ) -> httpx.Response:
        async with self._request_with_retries(
            method, url, retry_on_auth=retry_on_auth, retry_on_transient=retry_on_transient, stream=False, **kwargs
        ) as response:
            # Preserve httpx's normal buffered Response interface for callers.
            response._content = await _read_bounded(
                response, DEFAULT_MAX_RESPONSE_BYTES, truncate=False
            )
            return response

    def stream_request(
        self,
        method: str,
        url: str,
        *,
        retry_on_auth: bool = True,
        retry_on_transient: bool = True,
        **kwargs: Any,
    ) -> AbstractAsyncContextManager[httpx.Response]:
        return self._request_with_retries(
            method, url, retry_on_auth=retry_on_auth, retry_on_transient=retry_on_transient, stream=True, **kwargs
        )

    @asynccontextmanager
    async def _request_with_retries(
        self,
        method: str,
        url: str,
        *,
        retry_on_auth: bool,
        retry_on_transient: bool,
        stream: bool,
        **kwargs: Any,
    ) -> AsyncIterator[httpx.Response]:
        if stream and "timeout" not in kwargs:
            timeout = httpx.Timeout(self._client.timeout)
            timeout.read = self.idle_timeout
            kwargs["timeout"] = timeout
        retries_left = self._retry_max_attempts - 1
        backoff = min(self._retry_base_delay, self._retry_max_delay)
        replayable = (
            isinstance(kwargs.get("content"), (str, bytes, type(None)))
            and isinstance(kwargs.get("data"), (Mapping, str, bytes, type(None)))
            and not kwargs.get("files")
        )
        # Allow one extra send for authentication recovery without spending a retry.
        for _ in range(self._retry_max_attempts + int(retry_on_auth)):
            delay = None
            async with self._client.stream(method, url, **kwargs) as response:
                response.extensions["llm_cookie_bridge_provider"] = self.provider_name
                response.extensions["llm_cookie_bridge_idle_timeout"] = self.idle_timeout
                status = response.status_code
                if status < 400:
                    yield response
                    return

                recover_auth = retry_on_auth and status in {401, 403}
                if recover_auth:
                    await response.aclose()
                elif (
                    retry_on_transient
                    and method.upper() in _IDEMPOTENT_METHODS
                    and replayable
                    and retries_left
                    and status in _RETRYABLE_STATUSES
                ):
                    delay = _retry_after_seconds(response.headers.get("Retry-After", ""))
                    if delay is None:
                        jitter = min(self._retry_jitter, self._retry_max_delay - backoff)
                        delay = min(self._retry_max_delay, backoff + uniform(0.0, jitter))

                if not recover_auth and (delay is None or delay > self._retry_max_delay):
                    body = await _read_bounded(response, MAX_ERROR_SNIPPET_BYTES, truncate=True)
                    message = body.decode(response.encoding or "utf-8", errors="replace")[:500]
                    raise ProviderResponseError(self.provider_name, status, message)

            if delay is None:
                retry_on_auth = False
                await self._recover_auth()
            else:
                retries_left -= 1
                backoff = min(self._retry_max_delay, backoff * 2)
                await asyncio.sleep(delay)


class VerifiedProvider(BaseProvider):
    """Adapter with a read-only verification probe and a compatible refresh API."""

    @abstractmethod
    async def verify(self, force: bool = False) -> None:
        raise NotImplementedError

    async def refresh(self, force: bool = False) -> None:
        cause = None
        try:
            await self.verify(force=force)
            return
        except VerificationError as exc:
            # Preserve the errors exposed by refresh and its auth callback.
            if exc.__cause__ is None:
                raise
            cause = exc.__cause__
        raise cause from None

    async def _verify_get(
        self,
        path: str,
        *,
        auth_message: str,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        try:
            return await self._verifier.get(
                self.provider_name, path, headers=headers, accept_redirect=True
            )
        except VerificationError as exc:
            if exc.status_code is not None and exc.status_code >= 400:
                raise exc from AuthenticationError(auth_message)
            raise
