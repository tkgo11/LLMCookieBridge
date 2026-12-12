from __future__ import annotations

import asyncio

import httpx
import pytest

from llm_cookie_bridge import (
    AuthenticationError,
    CookieRefreshResult,
    LLMCookieBridge,
    ProviderResponseError,
)


SESSION_PATH = "/api/auth/session"


async def authenticated_request(bridge: LLMCookieBridge) -> httpx.Response:
    await bridge.provider.ensure_authenticated()
    return await bridge.provider.request("GET", "/resource")


async def test_eight_requests_share_initial_refresh() -> None:
    refreshes = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal refreshes
        if request.url.path == SESSION_PATH:
            refreshes += 1
            await asyncio.sleep(0)
            return httpx.Response(200, json={"accessToken": "fresh-token"})
        assert request.url.path == "/resource"
        assert request.headers["authorization"] == "Bearer fresh-token"
        return httpx.Response(200, json={"ok": True})

    async with LLMCookieBridge.create("chatgpt", transport=httpx.MockTransport(handler)) as bridge:
        responses = await asyncio.gather(*(authenticated_request(bridge) for _ in range(8)))

    assert refreshes == 1
    assert [response.json() for response in responses] == [{"ok": True}] * 8


async def test_failed_initial_refresh_leaves_no_partial_state_for_any_caller() -> None:
    validation_started = asyncio.Event()
    release_validation = asyncio.Event()
    refreshes = 0
    callbacks = 0
    resource_requests = 0

    def refresh_callback(provider_name: str) -> CookieRefreshResult:
        nonlocal callbacks
        assert provider_name == "chatgpt"
        callbacks += 1
        return CookieRefreshResult(cookies={"session": "candidate"}, metadata={"source": "callback"})

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal refreshes, resource_requests
        if request.url.path == SESSION_PATH:
            refreshes += 1
            if "session=candidate" in request.headers.get("cookie", ""):
                validation_started.set()
                await release_validation.wait()
            return httpx.Response(401, headers={"set-cookie": "unverified=1; Path=/"})
        assert request.url.path == "/resource"
        resource_requests += 1
        return httpx.Response(200)

    async def request_during_validation(bridge: LLMCookieBridge) -> httpx.Response:
        await validation_started.wait()
        return await authenticated_request(bridge)

    async def release_after_callers_arrive() -> None:
        await validation_started.wait()
        await asyncio.sleep(0)
        release_validation.set()

    async with asyncio.timeout(5), LLMCookieBridge.create(
        "chatgpt", refresh_callback=refresh_callback, transport=httpx.MockTransport(handler)
    ) as bridge:
        *results, _ = await asyncio.gather(
            authenticated_request(bridge),
            *(request_during_validation(bridge) for _ in range(7)),
            release_after_callers_arrive(),
            return_exceptions=True,
        )

        assert [type(result) for result in results] == [AuthenticationError] * 8
        assert bridge.provider.cookies == {}
        assert bridge.provider._auth_state == {}

    assert (refreshes, callbacks, resource_requests) == (2, 1, 0)


@pytest.mark.parametrize("explicit_bridge_refresh", [False, True])
async def test_forced_refresh_joins_refresh_in_flight(explicit_bridge_refresh: bool) -> None:
    refresh_started = asyncio.Event()
    release_refresh = asyncio.Event()
    refreshes = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal refreshes
        assert request.url.path == SESSION_PATH
        refreshes += 1
        refresh_started.set()
        await release_refresh.wait()
        return httpx.Response(200, json={"accessToken": "fresh-token"})

    async def force_during_refresh(bridge: LLMCookieBridge) -> None:
        await refresh_started.wait()
        if explicit_bridge_refresh:
            await bridge.refresh(force=True)
        else:
            await bridge.provider.ensure_authenticated(force=True)

    async def release_after_force_arrives() -> None:
        await refresh_started.wait()
        await asyncio.sleep(0)
        release_refresh.set()

    async with asyncio.timeout(5), LLMCookieBridge.create(
        "chatgpt", transport=httpx.MockTransport(handler)
    ) as bridge:
        await asyncio.gather(
            bridge.provider.ensure_authenticated(),
            force_during_refresh(bridge),
            release_after_force_arrives(),
        )
        assert refreshes == 1

        await bridge.refresh(force=True)
        assert refreshes == 2


async def test_explicit_refresh_that_can_skip_does_not_absorb_forced_refresh() -> None:
    refreshes = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal refreshes
        assert request.url.path == SESSION_PATH
        refreshes += 1
        return httpx.Response(200, json={"accessToken": "fresh-token"})

    async with LLMCookieBridge.create(
        "chatgpt", access_token="old-token", transport=httpx.MockTransport(handler)
    ) as bridge:
        await asyncio.gather(bridge.refresh(), bridge.refresh(force=True))

    assert refreshes == 1


async def test_concurrent_401_recovery_installs_cookies_before_retry() -> None:
    rejected = asyncio.Barrier(8)
    callbacks = 0
    refreshes = 0
    retried = 0

    async def refresh_callback(provider_name: str) -> dict[str, str]:
        nonlocal callbacks
        assert provider_name == "chatgpt"
        callbacks += 1
        await asyncio.sleep(0)
        return {"session": "fresh"}

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal refreshes, retried
        cookie = request.headers.get("cookie", "")
        if request.url.path == SESSION_PATH:
            refreshes += 1
            assert cookie == "session=fresh"
            return httpx.Response(200, json={"accessToken": "fresh-token"})
        assert request.url.path == "/resource"
        if cookie == "session=stale":
            await rejected.wait()
            return httpx.Response(401)
        assert cookie == "session=fresh"
        assert request.headers["authorization"] == "Bearer fresh-token"
        retried += 1
        return httpx.Response(200)

    async with asyncio.timeout(5), LLMCookieBridge.create(
        "chatgpt",
        cookies={"session": "stale"},
        refresh_callback=refresh_callback,
        transport=httpx.MockTransport(handler),
    ) as bridge:
        responses = await asyncio.gather(*(bridge.provider.request("GET", "/resource") for _ in range(8)))

    assert [response.status_code for response in responses] == [200] * 8
    assert (callbacks, refreshes, retried) == (1, 1, 8)


async def test_401_during_explicit_refresh_still_runs_cookie_callback() -> None:
    refresh_started = asyncio.Event()
    rejected = asyncio.Event()
    session_cookies: list[str] = []

    def refresh_callback(provider_name: str) -> dict[str, str]:
        assert provider_name == "chatgpt"
        return {"session": "fresh"}

    async def handler(request: httpx.Request) -> httpx.Response:
        cookie = request.headers["cookie"]
        if request.url.path == SESSION_PATH:
            session_cookies.append(cookie)
            if cookie == "session=stale":
                refresh_started.set()
                await rejected.wait()
                await asyncio.sleep(0)
            return httpx.Response(200, json={"accessToken": "fresh-token"})
        assert request.url.path == "/resource"
        if cookie == "session=stale":
            rejected.set()
            return httpx.Response(401)
        assert cookie == "session=fresh"
        return httpx.Response(200)

    async def request_during_refresh(bridge: LLMCookieBridge) -> httpx.Response:
        await refresh_started.wait()
        return await bridge.provider.request("GET", "/resource")

    async with asyncio.timeout(5), LLMCookieBridge.create(
        "chatgpt",
        cookies={"session": "stale"},
        refresh_callback=refresh_callback,
        transport=httpx.MockTransport(handler),
    ) as bridge:
        _, response = await asyncio.gather(bridge.refresh(force=True), request_during_refresh(bridge))

    assert response.status_code == 200
    assert session_cookies == ["session=stale", "session=fresh"]


@pytest.mark.parametrize("session_status", [200, 401])
async def test_request_401_recovery_is_bounded(session_status: int) -> None:
    calls: list[str] = []

    def refresh_callback(provider_name: str) -> CookieRefreshResult:
        assert provider_name == "chatgpt"
        return CookieRefreshResult(cookies={"session": "candidate"}, metadata={"source": "callback"})

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == SESSION_PATH:
            return httpx.Response(
                session_status,
                json={"accessToken": "new-token"},
                headers={"set-cookie": "unverified=1; Path=/"},
            )
        assert request.url.path == "/resource"
        return httpx.Response(401)

    async with LLMCookieBridge.create(
        "chatgpt",
        access_token="old-token",
        cookies={"session": "stale"},
        refresh_callback=refresh_callback,
        transport=httpx.MockTransport(handler),
    ) as bridge:
        if session_status == 401:
            with pytest.raises(AuthenticationError, match="session bootstrap failed"):
                await bridge.provider.request("GET", "/resource")
            assert calls == ["/resource", SESSION_PATH]
            assert bridge.provider.cookies == {"session": "stale"}
            assert bridge.provider._auth_state == {"access_token": "old-token"}
        else:
            with pytest.raises(ProviderResponseError, match="HTTP 401"):
                await bridge.provider.request("GET", "/resource")
            assert calls == ["/resource", SESSION_PATH, "/resource"]
