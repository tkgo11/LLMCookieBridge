"""HTTP boundary that keeps transport exception details out of tracebacks."""
from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx

from .exceptions import BridgeError
from .redaction import redact


def _transport_error(exc: Exception) -> Exception:
    # Retain the httpx / OS exception hierarchy without retaining the original
    # exception, request, response, or any potentially credential-bearing fields.
    message = f"HTTP transport failed ({type(exc).__name__}): {redact(str(exc))}"
    if isinstance(exc, httpx.HTTPError):
        original = next(
            cls for cls in type(exc).__mro__
            if cls.__module__ == "httpx" and issubclass(cls, httpx.HTTPError)
        )
        safe_type = type(f"Safe{original.__name__}", (original, BridgeError), {})
        if issubclass(original, httpx.HTTPStatusError):
            request = httpx.Request("GET", "https://redacted.invalid/")
            response = httpx.Response(exc.response.status_code, request=request)
            return safe_type(message, request=request, response=response)
        if issubclass(original, httpx.RequestError):
            return safe_type(message, request=None)
        return safe_type(message)
    original = next(
        cls for cls in type(exc).__mro__
        if cls.__module__ == "builtins" and issubclass(cls, OSError)
    )
    safe_type = type(f"Safe{original.__name__}", (original, BridgeError), {})
    return safe_type(message)


class _SafeStream(httpx.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream) -> None:
        self._stream = stream

    async def __aiter__(self) -> AsyncIterator[bytes]:
        error = None
        try:
            async for chunk in self._stream:
                yield chunk
        except (httpx.HTTPError, OSError) as exc:
            error = _transport_error(exc)
        if error is not None:
            raise error from None

    async def aclose(self) -> None:
        error = None
        try:
            await self._stream.aclose()
        except (httpx.HTTPError, OSError) as exc:
            error = _transport_error(exc)
        if error is not None:
            raise error from None


class SafeAsyncClient(httpx.AsyncClient):
    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        error = None
        try:
            response = await super().send(request, **kwargs)
        except (httpx.HTTPError, OSError) as exc:
            error = _transport_error(exc)
        if error is not None:
            raise error from None
        response.stream = _SafeStream(response.stream)
        return response
