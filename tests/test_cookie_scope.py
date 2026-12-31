import httpx
import pytest

from llm_cookie_bridge import LLMCookieBridge


@pytest.mark.parametrize("name", ["felo", "iask", "zai"])
async def test_new_official_api_key_modes_are_not_available(name):
    with pytest.raises(TypeError, match="api_key"):
        async with LLMCookieBridge.create(
            name, api_key="fixture-only", transport=httpx.MockTransport(
                lambda request: pytest.fail("Unexpected API request")
            )
        ):
            pass


async def test_arena_keeps_legacy_web_session_host():
    async with LLMCookieBridge.create(
        "lmarena", cookies={"session": "fixture-session"},
        transport=httpx.MockTransport(
            lambda request: pytest.fail("Unexpected request")
        ),
    ) as bridge:
        assert bridge.provider.base_url == "https://lmarena.ai"
