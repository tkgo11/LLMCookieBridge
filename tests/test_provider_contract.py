"""Contracts shared by registered providers and provider modules.

Provider authentication and wire formats differ; their public common interface is
refresh/stream_chat, not a uniform cookie validator or response parser.
"""
from __future__ import annotations

import inspect
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest

from llm_cookie_bridge import ProviderResponseError
from llm_cookie_bridge.client import _PROVIDERS
from llm_cookie_bridge.providers.base import BaseProvider

ROOT = Path(__file__).resolve().parents[1]
PROVIDER_DIR = ROOT / "src" / "llm_cookie_bridge" / "providers"
MODULES = sorted(p.stem for p in PROVIDER_DIR.glob("*.py") if not p.stem.startswith("_") and p.stem != "base")
PROVIDERS = sorted(_PROVIDERS.items())


def _readme_names() -> list[str]:
    table = (ROOT / "README.md").read_text(encoding="utf-8").split("| `create()` name |", 1)[1].split("\n\n", 1)[0]
    return re.findall(r"^\| `([^`]+)` \|", table, re.MULTILINE)


def _assert_interface(name: str, cls: type[BaseProvider]) -> None:
    assert issubclass(cls, BaseProvider)
    assert cls.provider_name == name
    url = urlparse(cls.default_base_url)
    assert url.scheme == "https" and url.hostname
    # Bind the arguments used by LLMCookieBridge, without relying on annotation spelling.
    inspect.signature(cls).bind(cookies={}, cookie_header=None, headers={}, timeout=30.0,
                                transport=None, refresh_callback=None,
                                allow_custom_base_url=False, follow_redirects=False)
    inspect.signature(cls.refresh).bind(None, force=False)
    inspect.signature(cls.stream_chat).bind(None, "hello")
    assert inspect.iscoroutinefunction(cls.refresh)
    assert inspect.isasyncgenfunction(cls.stream_chat)


def test_registry_and_readme_are_bijective() -> None:
    names = _readme_names()
    assert len(names) == len(set(names)), "duplicate README provider name"
    assert set(names) == set(_PROVIDERS)
    declared = [cls.provider_name for cls in _PROVIDERS.values()]
    assert len(declared) == len(set(declared)), "duplicate provider_name"


@pytest.mark.parametrize("name,cls", PROVIDERS, ids=[name for name, _ in PROVIDERS])
def test_registered_provider_interface(name: str, cls: type[BaseProvider]) -> None:
    _assert_interface(name, cls)
    assert cls.__module__ == f"llm_cookie_bridge.providers.{name}"


@pytest.mark.parametrize("module", MODULES)
def test_module_is_registered(module: str) -> None:
    matches = [cls for cls in _PROVIDERS.values() if cls.__module__ == f"llm_cookie_bridge.providers.{module}"]
    assert len(matches) == 1, f"{module} must have exactly one registered provider"


@pytest.mark.parametrize("module", MODULES)
def test_import_does_not_use_network(module: str) -> None:
    # A fresh interpreter catches first imports, including package initialization.
    code = '''\
import importlib, socket, sys

def forbidden(*args, **kwargs):
    raise AssertionError("network I/O during import")
socket.socket.connect = forbidden
socket.socket.connect_ex = forbidden
socket.socket.sendto = forbidden
socket.create_connection = forbidden
socket.getaddrinfo = forbidden
importlib.import_module("llm_cookie_bridge.providers." + sys.argv[1])
'''
    result = subprocess.run([sys.executable, "-c", code, module], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name,cls", PROVIDERS, ids=[name for name, _ in PROVIDERS])
async def test_http_status_errors_use_public_exception(name: str, cls: type[BaseProvider]) -> None:
    provider = cls(transport=httpx.MockTransport(lambda request: httpx.Response(500, text="failed")))
    try:
        with pytest.raises(ProviderResponseError) as error:
            await provider.request("GET", "/", retry_on_auth=False)
        assert error.value.provider == name
        assert error.value.status_code == 500
        with pytest.raises(ProviderResponseError):
            async with provider.stream_request("GET", "/", retry_on_auth=False):
                pytest.fail("error response was exposed")
    finally:
        await provider.close()


def test_contract_rejects_broken_provider() -> None:
    class BrokenProvider(_PROVIDERS["abacus"]):
        provider_name = "wrong"

    with pytest.raises(AssertionError):
        _assert_interface("abacus", BrokenProvider)


@pytest.mark.parametrize("name,cls", PROVIDERS, ids=[name for name, _ in PROVIDERS])
async def test_cookie_header_reaches_provider_host(name: str, cls: type[BaseProvider]) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200)

    provider = cls(cookie_header="contract_cookie=example", transport=httpx.MockTransport(handler))
    try:
        await provider.request("GET", "/", retry_on_auth=False)
        assert requests[0].url.host == urlparse(cls.default_base_url).hostname
        assert "contract_cookie=example" in requests[0].headers["cookie"]
    finally:
        await provider.close()
