"""Mock-transport tests for the Meta AI provider."""
from __future__ import annotations

import json
import warnings

import httpx
import pytest

from llm_cookie_bridge import LLMCookieBridge


@pytest.mark.asyncio
async def test_meta_anonymous_tos_and_stream() -> None:
    """Meta AI with anonymous access: TOS failure falls back gracefully."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/":
            html = (
                '"LSD",[],{"token":"lsd-token"}'
                '"DTSGInitialData",[],{"token":"dtsg-token"}'
                '"abra_csrf":{"value":"csrf-token"}'
                '"datr":{"value":"datr-token"}'
                '"_js_datr":{"value":"js-datr"}'
            )
            return httpx.Response(200, text=html)
        if request.url.path == "/api/graphql/":
            body = request.content.decode()
            if "useAbraAcceptTOSForTempUserMutation" in body:
                cookie_header = request.headers.get("cookie", "")
                assert "_js_datr=js-datr" in cookie_header
                assert "abra_csrf=csrf-token" in cookie_header
                assert "datr=datr-token" in cookie_header
                assert "2000-02-03" in body
                return httpx.Response(400, text="error")
            if "useAbraSendMessageMutation" in body:
                line1 = json.dumps(
                    {
                        "data": {
                            "node": {
                                "bot_response_message": {
                                    "streaming_state": "STREAMING",
                                    "snippet": "Hello Meta!",
                                }
                            }
                        }
                    }
                )
                line2 = json.dumps(
                    {
                        "data": {
                            "node": {
                                "bot_response_message": {
                                    "streaming_state": "OVERALL_DONE",
                                    "snippet": "Hello Meta!",
                                    "fetch_id": None,
                                }
                            }
                        }
                    }
                )
                return httpx.Response(200, text=line1 + "\n" + line2 + "\n")
            return httpx.Response(200, json={})
        raise AssertionError(f"Unexpected: {request.method} {request.url}")

    bridge = LLMCookieBridge.create(
        "meta",
        transport=httpx.MockTransport(handler),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        async with bridge:
            response = await bridge.chat("hello", birthday="2000-02-03")

    assert "Hello" in response.text


async def test_meta_token_extraction() -> None:
    """Verify LSD/DTSG token extraction from page HTML."""
    from llm_cookie_bridge.providers.meta import MetaAIProvider

    provider = MetaAIProvider()
    html = (
        '"LSD",[],{"token":"my-lsd-value"}'
        '"DTSGInitialData",[],{"token":"my-dtsg-value"}'
    )
    lsd_m = provider._LSD_PATTERN.search(html)
    dtsg_m = provider._DTSG_PATTERN.search(html)
    assert lsd_m and lsd_m.group(1) == "my-lsd-value"
    assert dtsg_m and dtsg_m.group(1) == "my-dtsg-value"
    await provider.close()


def test_meta_instantiation() -> None:
    bridge = LLMCookieBridge.create("meta")
    assert bridge.provider.provider_name == "meta"


@pytest.mark.parametrize("endpoint", ["refresh", "tos"])
async def test_meta_oversized_response_is_rejected(endpoint, monkeypatch) -> None:
    from llm_cookie_bridge.exceptions import ParseError
    from llm_cookie_bridge.providers import meta

    monkeypatch.setattr(meta, "DEFAULT_MAX_RESPONSE_BYTES", 4)

    class Body(httpx.AsyncByteStream):
        def __init__(self):
            self.read_count = 0
            self.closed = False

        async def __aiter__(self):
            for chunk in (b"1234", b"5", b"never read"):
                self.read_count += 1
                yield chunk

        async def aclose(self):
            self.closed = True

    body = Body()
    async with meta.MetaAIProvider(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=body))
    ) as provider:
        with pytest.raises(ParseError, match="response exceeds byte limit"):
            if endpoint == "refresh":
                await provider.refresh()
            else:
                await provider._accept_tos("lsd", "", "", "")
    assert body.read_count == 2
    assert body.closed


async def test_meta_small_refresh_and_tos_responses() -> None:
    from llm_cookie_bridge.providers.meta import MetaAIProvider

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, text='"LSD",[],{"token":"lsd"}')
        return httpx.Response(200, json={"data": {"xab_abra_accept_terms_of_service": {
            "new_temp_user_auth": {"access_token": "token"}
        }}})

    async with MetaAIProvider(transport=httpx.MockTransport(handler)) as provider:
        await provider.refresh()
        assert provider._auth_state["lsd"] == "lsd"
        assert provider._auth_state["access_token"] == "token"
