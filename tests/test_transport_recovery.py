import traceback

import httpx
import pytest

from llm_cookie_bridge import LLMCookieBridge
from llm_cookie_bridge._http import SafeAsyncClient

SECRET = "cookie-token-private-value"


async def test_characterai_tries_next_auth_host():
    hosts = []
    def handler(request):
        hosts.append(request.url.host)
        if len(hosts) == 1:
            raise httpx.ConnectError(SECRET, request=request)
        return httpx.Response(200, json={"user": {"user": {"id": "user-1"}}})
    async with LLMCookieBridge.create("characterai", auth_token=SECRET, transport=httpx.MockTransport(handler)) as bridge:
        await bridge.refresh()
        assert bridge.provider._auth_state["user_id"] == "user-1"
    assert hosts == ["plus.character.ai", "character.ai"]


@pytest.mark.parametrize("provider,body", [
    ("bolt", b'{"type":"text-delta","textDelta":"hello"}\n'),
    ("felo", b'data: {"text":"hello"}\n\n'),
])
async def test_bootstrap_transport_failure_still_allows_chat(provider, body):
    calls = []
    def handler(request):
        calls.append(request.url.path)
        if request.url.path == "/":
            raise httpx.ConnectError(SECRET, request=request)
        return httpx.Response(200, content=body)
    async with LLMCookieBridge.create(provider, transport=httpx.MockTransport(handler)) as bridge:
        result = await bridge.chat("hi")
        assert result.text == "hello"
    assert calls[0] == "/" and len(calls) == 2


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout, OSError, FileNotFoundError])
async def test_sanitized_transport_error_preserves_type_and_has_no_chain(error_type):
    def handler(request):
        try:
            raise ValueError(SECRET)
        except ValueError as cause:
            raise error_type(SECRET) from cause
    async with SafeAsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(error_type) as caught:
            await client.get("https://example.test", headers={"cookie": SECRET})
    error = caught.value
    assert SECRET not in str(error)
    assert SECRET not in repr(error)
    assert SECRET not in "".join(traceback.format_exception(error))
    assert error.__cause__ is None and error.__context__ is None
