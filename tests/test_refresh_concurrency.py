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

async def test_recovery_continues_after_insufficient_refresh_fails() -> None:
    started = asyncio.Event()
    rejected = asyncio.Event()
    validations = []

    async def handler(request: httpx.Request) -> httpx.Response:
        cookie = request.headers.get("cookie", "")
        if request.url.path == SESSION_PATH:
            validations.append(cookie)
            if cookie == "session=stale":
                started.set()
                await rejected.wait()
                await asyncio.sleep(0)
                return httpx.Response(401)
            return httpx.Response(200, json={"accessToken": "new"})
        if cookie == "session=stale":
            rejected.set()
            return httpx.Response(401)
        return httpx.Response(200)

    async with asyncio.timeout(5), LLMCookieBridge.create(
        "chatgpt", cookies={"session": "stale"},
        refresh_callback=lambda _: {"session": "fresh"}, transport=httpx.MockTransport(handler),
    ) as bridge:
        explicit = asyncio.create_task(bridge.refresh(force=True))
        await started.wait()
        response = await bridge.provider.request("GET", "/resource")
        with pytest.raises(AuthenticationError):
            await explicit
        assert response.status_code == 200
    assert validations == ["session=stale", "session=fresh"]


async def test_close_cancels_and_awaits_shielded_refresh() -> None:
    callback_started = asyncio.Event()
    callback_finished = asyncio.Event()
    validations = 0

    async def callback(_: str) -> dict[str, str]:
        callback_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            callback_finished.set()
        return {"session": "fresh"}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal validations
        validations += 1
        return httpx.Response(401)

    async with asyncio.timeout(5):
        bridge = LLMCookieBridge.create("chatgpt", refresh_callback=callback, transport=httpx.MockTransport(handler))
        caller = asyncio.create_task(bridge.provider.ensure_authenticated())
        await callback_started.wait()
        task = bridge.provider._refresh_task
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        await bridge.aclose()
        assert callback_finished.is_set()
        assert task is not None and task.done() and task.cancelled()
        assert bridge.provider.client.is_closed
        assert validations == 1


async def test_poe_chat_state_survives_failed_concurrent_refresh() -> None:
    chat_started = asyncio.Event()
    refresh_started = asyncio.Event()
    release_refresh = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/"
        refresh_started.set()
        await release_refresh.wait()
        return httpx.Response(200, text="no formkey")

    async with asyncio.timeout(5), LLMCookieBridge.create(
        "poe", cookies={"p-b": "b", "p-lat": "lat"}, formkey="old",
        transport=httpx.MockTransport(handler),
    ) as bridge:
        async def gql(operation: str, variables: dict) -> dict:
            if operation == "SendMessageMutation":
                chat_started.set()
                await refresh_started.wait()
                return {"data": {"messageEdgeCreate": {"status": "success", "chat": {"chatCode": "code", "chatId": 123}}}}
            return {"data": {"chatOfCode": {"messagesConnection": {"edges": [{"node": {"author": "bot", "state": "complete", "text": "hello"}}]}}}}

        bridge.provider._gql = gql
        chat = asyncio.create_task(bridge.chat("hello"))
        await chat_started.wait()
        refresh = asyncio.create_task(bridge.refresh(force=True))
        await refresh_started.wait()
        await chat
        release_refresh.set()
        with pytest.raises(AuthenticationError):
            await refresh
        assert bridge.provider._auth_state["chat_code"] == "code"
        assert bridge.provider._auth_state["chat_id"] == 123
        assert bridge.provider._auth_state["formkey"] == "old"

async def test_bootstrap_recovers_after_joining_failed_explicit_refresh() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    calls: list[str] = []
    callbacks = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        cookie = request.headers.get("cookie", "")
        calls.append(cookie)
        if len(calls) == 1:
            started.set()
            await release.wait()
        if cookie == "session=stale":
            return httpx.Response(401)
        return httpx.Response(200, json={"accessToken": "new"})

    def callback(_: str) -> dict[str, str]:
        nonlocal callbacks
        callbacks += 1
        return {"session": "fresh"}

    async with asyncio.timeout(5), LLMCookieBridge.create(
        "chatgpt", cookies={"session": "stale"}, refresh_callback=callback,
        transport=httpx.MockTransport(handler),
    ) as bridge:
        explicit = asyncio.create_task(bridge.refresh(force=True))
        await started.wait()
        bootstrap = asyncio.create_task(bridge.provider.ensure_authenticated())
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(AuthenticationError):
            await explicit
        await bootstrap
        assert bridge.provider.client.headers["authorization"] == "Bearer new"
    assert calls == ["session=stale", "session=stale", "session=fresh"]
    assert callbacks == 1


@pytest.mark.parametrize("direct", [False, True])
async def test_verify_waits_for_failed_refresh_before_installing_token(direct: bool) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path == "/resource":
            assert request.headers["authorization"] == "Bearer verified"
            return httpx.Response(200)
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
            return httpx.Response(401)
        return httpx.Response(200, json={"accessToken": "verified"})

    async with asyncio.timeout(5), LLMCookieBridge.create(
        "chatgpt", access_token="old", transport=httpx.MockTransport(handler),
    ) as bridge:
        refresh = asyncio.create_task(bridge.refresh(force=True))
        await started.wait()
        verify = asyncio.create_task(
            bridge.provider.verify(force=True) if direct else bridge.verify(force=True)
        )
        await asyncio.sleep(0)
        assert calls == 1
        release.set()
        with pytest.raises(AuthenticationError):
            await refresh
        await verify
        assert bridge.provider._auth_state["access_token"] == "verified"
        await bridge.provider.ensure_authenticated()
        assert (await bridge.provider.request("GET", "/resource")).status_code == 200
        assert calls == 2

async def test_cached_auth_recovers_after_joining_failed_explicit_refresh() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    calls: list[str] = []
    callbacks = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        cookie = request.headers.get("cookie", "")
        if request.url.path == "/resource":
            assert request.headers["authorization"] == "Bearer new"
            assert cookie == "session=fresh"
            return httpx.Response(200)
        calls.append(cookie)
        if len(calls) == 1:
            started.set()
            await release.wait()
        if cookie == "session=stale":
            return httpx.Response(401)
        return httpx.Response(200, json={"accessToken": "new"})

    async def callback(_: str) -> dict[str, str]:
        nonlocal callbacks
        callbacks += 1
        await asyncio.sleep(0)
        return {"session": "fresh"}

    async with asyncio.timeout(5), LLMCookieBridge.create(
        "chatgpt", access_token="old", cookies={"session": "stale"},
        refresh_callback=callback, transport=httpx.MockTransport(handler),
    ) as bridge:
        explicit = asyncio.create_task(bridge.refresh(force=True))
        await started.wait()
        callers = [asyncio.create_task(authenticated_request(bridge)) for _ in range(4)]
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(AuthenticationError):
            await explicit
        responses = await asyncio.gather(*callers)
        assert [response.status_code for response in responses] == [200] * 4
        assert bridge.provider._auth_state["access_token"] == "new"
    assert calls == ["session=stale", "session=stale", "session=fresh"]
    assert callbacks == 1


@pytest.mark.parametrize("fails", [True, False])
async def test_refresh_cookie_changes_are_isolated_from_concurrent_responses(fails: bool) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/resource"
        return httpx.Response(200, headers=[
            ("set-cookie", "chat=updated; Path=/"),
            ("set-cookie", "new_chat=added; Path=/"),
        ])

    async with asyncio.timeout(5), LLMCookieBridge.create(
        "chatgpt", transport=httpx.MockTransport(handler),
    ) as bridge:
        provider = bridge.provider
        jar = provider.client.cookies
        jar.set("chat", "old", domain="chatgpt.com", path="/")
        jar.set("changed", "old", domain="chatgpt.com", path="/")
        jar.set("removed", "old", domain="chatgpt.com", path="/")

        async def refresh() -> None:
            provider.client.cookies.set("changed", "refresh", domain="chatgpt.com", path="/")
            provider.client.cookies.delete("removed", domain="chatgpt.com", path="/")
            provider.client.cookies.set("new_refresh", "added", domain="chatgpt.com", path="/")
            started.set()
            await release.wait()
            if fails:
                raise AuthenticationError("refresh failed")

        from llm_cookie_bridge.providers.base import _RefreshMode

        task = asyncio.create_task(provider._run_auth_refresh(refresh, _RefreshMode.AUTHENTICATE))
        await started.wait()
        await provider.request("GET", "/resource")
        release.set()
        if fails:
            with pytest.raises(AuthenticationError, match="refresh failed"):
                await task
        else:
            await task

        assert jar.get("chat", domain="chatgpt.com", path="/") == "updated"
        assert jar.get("new_chat", domain="chatgpt.com", path="/") == "added"
        assert jar.get("changed", domain="chatgpt.com", path="/") == ("old" if fails else "refresh")
        assert jar.get("removed", domain="chatgpt.com", path="/") == ("old" if fails else None)
        assert jar.get("new_refresh", domain="chatgpt.com", path="/") == (None if fails else "added")
