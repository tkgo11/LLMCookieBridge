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

async def test_arena_uses_documented_api_and_requires_key():
    import json
    from llm_cookie_bridge import AuthenticationError
    seen = []
    def handler(request):
        seen.append(request)
        assert request.url.host == "api.arena.ai"
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer fixture-key"
        assert json.loads(request.content) == {"model":"arena-auto","messages":[{"role":"user","content":"Hi"}],"stream":True}
        return httpx.Response(200,text='data: {"id":"r1","choices":[{"delta":{"content":"Hello"},"finish_reason":"stop"}]}\n\n')
    transport=httpx.MockTransport(handler)
    async with LLMCookieBridge.create("lmarena",transport=transport) as bridge:
        with pytest.raises(AuthenticationError):
            await bridge.chat("Hi")
    assert not seen
    async with LLMCookieBridge.create("lmarena",auth_token="fixture-key",transport=transport) as bridge:
        result=await bridge.chat("Hi")
    assert result.text=="Hello" and result.message_id=="r1"
    assert len(seen)==1

async def test_official_felo_api_answer():
    import json
    def handler(request):
        assert request.url.host=="openapi.felo.ai"
        assert request.url.path=="/v2/chat"
        assert request.headers["authorization"]=="Bearer fixture-key"
        assert "cookie" not in request.headers
        assert json.loads(request.content)=={"query":"Hi","accept_language":"en"}
        return httpx.Response(200,json={"status":200,"code":"OK","data":{"id":"a","message_id":"b","answer":"Hello","resources":[]}})
    async with LLMCookieBridge.create("felo",api_key="fixture-key",transport=httpx.MockTransport(handler)) as bridge:
        result=await bridge.chat("Hi")
    assert result.text=="Hello" and result.message_id=="b"

async def test_official_zai_api_without_web_bootstrap():
    import json
    def handler(request):
        assert request.url.host=="api.z.ai"
        assert request.url.path=="/api/paas/v4/chat/completions"
        assert request.headers["authorization"]=="Bearer fixture-key"
        assert "cookie" not in request.headers
        assert json.loads(request.content)=={"model":"glm-5.4","messages":[{"role":"user","content":"Hi"}],"stream":True}
        return httpx.Response(200,text='data: {"id":"r2","choices":[{"delta":{"content":"Hello"},"finish_reason":"stop"}]}\n\n')
    async with LLMCookieBridge.create("zai",api_key="fixture-key",transport=httpx.MockTransport(handler)) as bridge:
        result=await bridge.chat("Hi")
    assert result.text=="Hello" and result.message_id=="r2"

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

@pytest.mark.parametrize("name,kwargs",[
    ("felo",{"api_key":"fixture-key"}), ("zai",{"api_key":"fixture-key"}),
    ("lmarena",{"auth_token":"fixture-key"}),
])
def test_official_api_does_not_forward_web_session_cookies(name,kwargs):
    with pytest.raises(ValueError,match="cookie"):
        LLMCookieBridge.create(name,cookies={"old":"session"},**kwargs)

async def test_official_iask_api_query():
    import json
    def handler(request):
        assert request.url.host=="api.iask.ai"
        assert request.url.path=="/v1/query"
        assert request.headers["authorization"]=="Bearer fixture-key"
        assert json.loads(request.content)=={"prompt":"Hi","mode":"question","detail_level":"detailed","stream":False}
        return httpx.Response(200,json={"response":{"message":"Hello"}})
    async with LLMCookieBridge.create("iask",api_key="fixture-key",transport=httpx.MockTransport(handler)) as bridge:
        result=await bridge.chat("Hi")
    assert result.text=="Hello" and result.metadata["streaming"] is False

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
