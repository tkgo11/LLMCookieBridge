from __future__ import annotations

import pytest

from llm_cookie_bridge import LLMCookieBridge
from llm_cookie_bridge.providers.base import _validated_base_url


@pytest.mark.parametrize("url", [
    "https://example.com", "https://EXAMPLE.COM", "https://example.com:443",
    "https://example.com/api", "https://example.com:443/api",
])
def test_same_origin_and_default_path(url: str) -> None:
    assert _validated_base_url("https://example.com/api", url, False) == url


@pytest.mark.parametrize("url", [
    "http://example.com", "https://evil.example", "https://example.com.evil.example",
    "https://user@example.com", "https://user:pass@example.com", "https://@example.com",
    "https://example.com:8443", "https://example.com:", "https://example.com:bad",
    "https://example.com:99999", "https://example.com.", "https://%65xample.com",
    "https://example.com/other", "https://example.com/api/other", "https://example.com//api",
    "https://example.com/api;param", "https://example.com?x=1", "https://example.com?",
    "https://example.com#fragment", "https://example.com#", "https://example.com\\@evil.example",
    " https://example.com", "https://example.com\n", "https://example.com\t.evil.example",
    "https://example.com/\x00", "https://example.com/\x80", "https://[invalid", "https://example.com/%61pi",
])
def test_rejects_unsafe_overrides(url: str) -> None:
    with pytest.raises(ValueError, match="base_url"):
        _validated_base_url("https://example.com/api", url, False)


def test_empty_default_and_opt_in() -> None:
    assert _validated_base_url("", None, False) == ""
    with pytest.raises(ValueError, match="base_url"):
        _validated_base_url("", "https://example.com", False)
    assert _validated_base_url("", "http://user:pass@elsewhere:123/path?q=1#f", True) == (
        "http://user:pass@elsewhere:123/path?q=1#f"
    )
    assert _validated_base_url("https://example.com", None, True) == "https://example.com"


def test_ipv6_literals() -> None:
    default = "https://[2001:db8::1]/api"
    assert _validated_base_url(default, "https://[2001:DB8::1]:443/api", False)
    for url in ("https://[2001:db8::2]", "https://[2001:db8::1]:8443", "https://[2001:db8::1]:"):
        with pytest.raises(ValueError, match="base_url"):
            _validated_base_url(default, url, False)


def test_idn_and_punycode_are_compared_without_implicit_conversion() -> None:
    for host in ("bücher.example", "xn--bcher-kva.example"):
        url = f"https://{host}"
        assert _validated_base_url(url, url.upper().replace("HTTPS", "https"), False)
    with pytest.raises(ValueError, match="base_url"):
        _validated_base_url("https://xn--bcher-kva.example", "https://bücher.example", False)


@pytest.mark.parametrize("provider,host", [
    ("chatgpt", "chatgpt.com"), ("claude", "claude.ai"), ("gemini", "gemini.google.com"),
])
def test_provider_creation(provider: str, host: str) -> None:
    url = f"https://{host.upper()}:443"
    bridge = LLMCookieBridge.create(provider, base_url=url)
    assert bridge.provider.base_url == url
    root_url = f"https://{host}/"
    bridge = LLMCookieBridge.create(provider, base_url=root_url)
    assert bridge.provider.base_url == root_url
    for suffix in (":8443", ".", "/evil", "/extra", "//", "?x=1", "#fragment"):
        with pytest.raises(ValueError, match="base_url"):
            LLMCookieBridge.create(provider, base_url=f"https://{host}{suffix}")
    with pytest.raises(ValueError, match="base_url"):
        LLMCookieBridge.create(provider, base_url=f"https://user@{host}")
