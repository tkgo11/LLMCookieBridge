from llm_cookie_bridge.exceptions import ProviderResponseError
from llm_cookie_bridge.redaction import redact
from llm_cookie_bridge.types import CookieRefreshResult


SECRET = "distinctive-session-token-7d2a986f"


def test_redaction_is_stable_and_does_not_expose_secret():
    assert redact(SECRET) == redact(SECRET)
    assert redact(SECRET) != redact(SECRET + "x")
    assert SECRET not in redact(SECRET)


def test_refresh_result_repr_hides_credentials_and_metadata():
    result = CookieRefreshResult(cookies={"session": SECRET}, cookie_header=f"session={SECRET}", metadata={"token": SECRET})
    assert SECRET not in repr(result)
    assert SECRET not in str(result)


def test_provider_response_error_hides_body():
    error = ProviderResponseError("example", 401, f"invalid cookie: {SECRET}")
    assert SECRET not in str(error)
    assert SECRET not in repr(error)
    assert SECRET not in error.message


async def test_transport_exception_cannot_leak_into_traceback_or_logs(caplog):
    import logging
    import traceback

    import httpx
    import pytest

    from llm_cookie_bridge import BridgeError, LLMCookieBridge

    def handler(request):
        try:
            raise ValueError(f"inner cookie {SECRET}")
        except ValueError as cause:
            raise httpx.ConnectError(f"Cookie: {SECRET}", request=request) from cause

    bridge = LLMCookieBridge.create(
        "chatgpt", cookies={"session": SECRET}, transport=httpx.MockTransport(handler)
    )
    with caplog.at_level(logging.DEBUG):
        try:
            await bridge.refresh()
        except BridgeError as error:
            formatted = traceback.format_exc()
            assert SECRET not in formatted
            assert SECRET not in str(error)
            assert error.__cause__ is None
            assert error.__context__ is None
        else:
            pytest.fail("expected a transport failure")
        finally:
            await bridge.aclose()
    assert all(SECRET not in record.getMessage() for record in caplog.records)


async def test_mid_stream_transport_error_is_safe(caplog):
    import logging
    import traceback

    import httpx
    import pytest

    from llm_cookie_bridge import BridgeError, LLMCookieBridge

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"data: {}\n\n"
            raise httpx.ReadError(f"connection reset with {SECRET}")

    def handler(request):
        return httpx.Response(200, stream=BrokenStream())

    bridge = LLMCookieBridge.create("chatgpt", access_token="token", transport=httpx.MockTransport(handler))
    with caplog.at_level(logging.DEBUG):
        try:
            async for _ in bridge.stream("hello"):
                pass
        except BridgeError:
            assert SECRET not in traceback.format_exc()
        else:
            pytest.fail("expected a stream failure")
        finally:
            await bridge.aclose()
    assert all(SECRET not in record.getMessage() for record in caplog.records)
