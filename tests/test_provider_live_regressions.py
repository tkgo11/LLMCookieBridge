import httpx
import pytest

from llm_cookie_bridge import LLMCookieBridge, ParseError, ProviderResponseError

def fixture_response(path, body, headers=None):
    def handler(request):
        if request.url.path == path:
            return httpx.Response(200, text=body, headers=headers or {})
        return httpx.Response(200)
    return httpx.MockTransport(handler)

async def test_scira_current_ui_message_stream():
    frames = [
        'data: {"type":"start","messageId":"m1"}',
        'data: {"type":"reasoning-delta","id":"r","delta":"internal"}',
        'data: {"type":"text-start","id":"t"}',
        'data: {"type":"text-delta","id":"t","delta":"BRIDGE_"}',
        'data: {"type":"text-delta","id":"t","delta":"TEST_OK"}',
        'data: {"type":"text-end","id":"t"}',
        'data: {"type":"finish","finishReason":"stop"}',
    ]
    transport=fixture_response("/api/search", "\n\n".join(frames)+"\n\n", {"content-type":"text/event-stream"})
    async with LLMCookieBridge.create("scira", transport=transport) as bridge:
        result=await bridge.chat("Hi")
    assert result.text=="BRIDGE_TEST_OK"

async def test_scira_error_event_does_not_report_success():
    body='data: {"type":"error","errorText":"provider error"}\n\n'
    async with LLMCookieBridge.create("scira", transport=fixture_response("/api/search",body)) as bridge:
        with pytest.raises(ParseError,match="stream"):
            await bridge.chat("Hi")

async def test_scira_blank_stream_does_not_report_success():
    body='data: {"type":"finish","finishReason":"stop"}\n\n'
    async with LLMCookieBridge.create("scira", transport=fixture_response("/api/search",body)) as bridge:
        with pytest.raises(ParseError,match="text"):
            await bridge.chat("Hi")

async def test_chat_redirect_not_misreported_as_empty_stream():
    def handler(request):
        if request.url.path=="/api/ask":
            return httpx.Response(301,headers={"location":"https://example.org/new"})
        return httpx.Response(200)
    async with LLMCookieBridge.create("komo",transport=httpx.MockTransport(handler)) as bridge:
        with pytest.raises(ProviderResponseError) as error:
            await bridge.chat("Hi")
    assert error.value.status_code==301

async def test_challenge_response_does_not_trigger_auth_recovery():
    calls=[]
    def handler(request):
        calls.append(request.url.path)
        if request.url.path=="/api/ask":
            return httpx.Response(403,headers={"cf-mitigated":"challenge"},text="private challenge page")
        return httpx.Response(200)
    async with LLMCookieBridge.create("komo",transport=httpx.MockTransport(handler)) as bridge:
        with pytest.raises(ProviderResponseError) as error:
            await bridge.chat("Hi")
    assert error.value.status_code==403
    assert "challenge" in str(error.value).lower()
    assert "private challenge page" not in str(error.value)
    assert calls==["/","/api/ask"]

async def test_zai_guest_missing_stops_without_inventing_chat():
    from llm_cookie_bridge import AuthenticationError
    calls=[]
    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(404,json={"detail":"Not Found"})
    async with LLMCookieBridge.create("zai",transport=httpx.MockTransport(handler)) as bridge:
        with pytest.raises(AuthenticationError,match="guest"):
            await bridge.chat("Hi")
    assert calls==["/api/v1/auths/guest"]

async def test_zai_web_token_failure_does_not_change_to_guest_identity():
    from llm_cookie_bridge import AuthenticationError
    calls=[]
    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(401,json={"detail":"Not authenticated"})
    async with LLMCookieBridge.create("zai",auth_token="fixture-session",
                                      transport=httpx.MockTransport(handler)) as bridge:
        with pytest.raises(AuthenticationError):
            await bridge.chat("Hi")
    assert calls==["/api/v2/chats/new"]

async def test_scira_incomplete_stream_not_done():
    body='data: {"type":"text-delta","id":"t","delta":"partial"}\n\n'
    async with LLMCookieBridge.create("scira",transport=fixture_response("/api/search",body)) as bridge:
        with pytest.raises(ParseError,match="finish"):
            await bridge.chat("Hi")

async def test_verifier_distinguishes_challenge_from_expired_session():
    from llm_cookie_bridge.verification import Verifier, VerificationError
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(
        403, headers={"cf-mitigated":"challenge"}, text="private page")),
        base_url="https://example.com") as client:
        with pytest.raises(VerificationError) as error:
            await Verifier(client,timeout=1).get("fixture","/")
    assert error.value.failure.value=="access_challenge"
    assert "private page" not in str(error.value)
