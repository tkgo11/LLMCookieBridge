from __future__ import annotations

import json

import httpx
import pytest

from llm_cookie_bridge import (
    AuthenticationError,
    LLMCookieBridge,
    VerificationError,
    VerificationFailure,
)


_BOOTSTRAP_HTML = (
    '"SNlM0e": "access-token"\n'
    '"cfb2h": "build-label"\n'
    '"FdrFJe": "session-id"\n'
    '"TuX5cc": "en"'
)


@pytest.mark.asyncio
async def test_gemini_bootstrap_and_parse_stream_frames() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/app":
            return httpx.Response(200, text=_BOOTSTRAP_HTML)
        if request.url.path.endswith("/StreamGenerate"):
            part_json = [None, ["cid-1", "rid-1"], None, None, [["candidate-1", ["Hello Gemini"]]]]
            frame_json = json.dumps([[None, None, json.dumps(part_json)]])
            body = f"{len(frame_json)}\n{frame_json}\n"
            return httpx.Response(200, text=body)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    bridge = LLMCookieBridge.create(
        "gemini",
        cookies={"__Secure-1PSID": "psid", "__Secure-1PSIDTS": "psidts"},
        transport=httpx.MockTransport(handler),
    )
    async with bridge:
        response = await bridge.chat("hello")

    assert response.text == "Hello Gemini"
    assert response.conversation_id == "cid-1"


@pytest.mark.asyncio
async def test_gemini_retries_transient_app_bootstrap_failure() -> None:
    responses = iter(
        [
            httpx.Response(503, text="Service Unavailable"),
            httpx.Response(200, text=_BOOTSTRAP_HTML),
        ]
    )
    paths: list[str] = []
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert "__Secure-1PSID=psid" in request.headers["cookie"]
        paths.append(request.url.path)
        return next(responses)

    bridge = LLMCookieBridge.create(
        "gemini",
        cookies={"__Secure-1PSID": "psid", "__Secure-1PSIDTS": "psidts"},
        transport=httpx.MockTransport(handler),
        verification_sleeper=sleep,
    )
    async with bridge:
        await bridge.refresh()
        await bridge.refresh()  # The successful bootstrap remains cached.

    assert paths == ["/app", "/app"]
    assert len(delays) == 1


@pytest.mark.asyncio
async def test_gemini_reports_missing_bootstrap_field_without_retry() -> None:
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        return httpx.Response(200, text='"cfb2h": "build-label"')

    async def unexpected_sleep(delay: float) -> None:
        pytest.fail(f"Unexpected delay: {delay}")

    bridge = LLMCookieBridge.create(
        "gemini",
        transport=httpx.MockTransport(handler),
        verification_sleeper=unexpected_sleep,
    )
    async with bridge:
        with pytest.raises(VerificationError) as failure:
            await bridge.verify()
        with pytest.raises(AuthenticationError, match="Gemini SNlM0e token not found"):
            await bridge.refresh()

    assert failure.value.failure is VerificationFailure.PROVIDER_CHANGED
    assert failure.value.status_code == 200
    assert requests == ["/app", "/app"]
