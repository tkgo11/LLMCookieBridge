"""Regression tests for the documented package-level contract (offline)."""
from __future__ import annotations

import dataclasses
import inspect
import json
from pathlib import Path
from typing import Any, TypedDict, get_args
import warnings

import httpx
import pytest

import llm_cookie_bridge as api
from llm_cookie_bridge.client import ProviderName, _PROVIDERS

ROOT = Path(__file__).resolve().parents[1]
EXPORTS = {
    "AuthenticationError", "BridgeError", "ChatChunk", "ChatResponse",
    "CookieRefreshResult", "LLMCookieBridge", "ParseError",
    "ProviderResponseError", "RateLimitError",
    "VerificationError", "VerificationFailure",
}


class ResponseShape(TypedDict):
    provider: str
    text: str
    conversation_id: str | None
    message_id: str | None
    raw_events: list[Any]
    metadata: dict[str, Any]


class ChunkShape(TypedDict):
    provider: str
    text: str
    delta: str
    done: bool
    conversation_id: str | None
    message_id: str | None
    raw: Any
    metadata: dict[str, Any]


def signature(callable_: Any) -> list[list[str]]:
    result = []
    for p in inspect.signature(callable_).parameters.values():
        default = p.default
        if default is inspect.Parameter.empty:
            default = '<required>'
        elif default is dataclasses._HAS_DEFAULT_FACTORY:
            default = '<factory>'
        else:
            default = repr(default)
        result.append([p.name, p.kind.name, default])
    return result


def test_exports_and_signatures() -> None:
    assert set(api.__all__) == EXPORTS
    assert len(api.__all__) == len(EXPORTS)
    readme = (ROOT / 'README.md').read_text()
    assert all(f'`{name}`' in readme for name in EXPORTS)
    callables = {name: getattr(api, name) for name in (
        'LLMCookieBridge', 'ChatResponse', 'ChatChunk', 'CookieRefreshResult',
        'ProviderResponseError',
    )}
    # Built-in exception constructors expose their signature on __init__.
    callables.update({name + '.__init__': getattr(api, name).__init__ for name in (
        'BridgeError', 'AuthenticationError', 'ParseError', 'RateLimitError',
    )})
    callables.update({f'LLMCookieBridge.{name}': getattr(api.LLMCookieBridge, name)
                      for name in ('create', 'refresh', 'chat', 'stream', 'aclose', '__aenter__', '__aexit__')})
    assert {name: signature(obj) for name, obj in callables.items()} == json.loads(
        (ROOT / 'tests/public_api_signatures.json').read_text()
    )


def test_registry_matches_documentation_and_literal() -> None:
    readme = (ROOT / 'README.md').read_text()
    table = readme.split('| `create()` name |', 1)[1].split('\n\n', 1)[0]
    documented = {line.split('`')[1] for line in table.splitlines() if line.startswith('| `')}
    assert set(_PROVIDERS) == set(get_args(ProviderName)) == documented
    assert all(isinstance(name, str) and isinstance(cls, type) and cls.provider_name == name
               for name, cls in _PROVIDERS.items())


def event(text: str) -> dict[str, Any]:
    return {'conversation_id': 'conv-1', 'message': {'id': 'msg-1',
        'author': {'role': 'assistant'}, 'content': {'parts': [text]}, 'metadata': {}}}


def transport(events: list[dict[str, Any]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == '/api/auth/session':
            return httpx.Response(200, json={'accessToken': 'token'})
        assert request.url.path == '/backend-api/conversation'
        return httpx.Response(200, text=''.join('data: ' + json.dumps(e) + '\n\n' for e in events) + 'data: [DONE]\n\n')
    return httpx.MockTransport(handler)


def check_shape(value: Any, cls: type, shape: type) -> dict[str, Any]:
    assert type(value) is cls
    data = dataclasses.asdict(value)
    assert data.keys() == shape.__annotations__.keys()
    assert isinstance(data['provider'], str) and isinstance(data['text'], str)
    assert data['conversation_id'] is None or isinstance(data['conversation_id'], str)
    assert data['message_id'] is None or isinstance(data['message_id'], str)
    assert isinstance(data['metadata'], dict)
    if cls is api.ChatResponse:
        assert isinstance(data['raw_events'], list)
    else:
        assert isinstance(data['delta'], str) and isinstance(data['done'], bool)
    assert json.loads(json.dumps(data)) == data
    return data


@pytest.mark.parametrize('events, expected', [([event('Hello')], 'Hello'), ([], '')])
async def test_chat_shapes(events: list[dict[str, Any]], expected: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        async with api.LLMCookieBridge.create('chatgpt', transport=transport(events)) as bridge:
            await bridge.refresh()
            response = await bridge.chat('hello')
        data = check_shape(response, api.ChatResponse, ResponseShape)
        assert data['provider'] == 'chatgpt' and data['text'] == expected
        assert data['conversation_id'] == ('conv-1' if events else None)
        assert data['raw_events'] == (events + [{'text': expected, 'done': True}])


async def test_stream_shapes_and_deltas() -> None:
    events = [event('Hello'), event('Hello world')]
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        async with api.LLMCookieBridge.create('chatgpt', transport=transport(events)) as bridge:
            chunks = [check_shape(c, api.ChatChunk, ChunkShape) async for c in bridge.stream('hello')]
    assert [(c['text'], c['delta'], c['done']) for c in chunks] == [
        ('Hello', 'Hello', False), ('Hello world', ' world', False), ('Hello world', '', True)]
    assert [c['raw'] for c in chunks] == events + [None]
    assert all(c['conversation_id'] == 'conv-1' and c['message_id'] == 'msg-1' for c in chunks)


def test_quick_start_verbatim(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    readme = (ROOT / 'README.md').read_text()
    code = readme.split('## Quick start', 1)[1].split('```python\n', 1)[1].split('```', 1)[0]
    original = api.LLMCookieBridge.create
    def create(*args: Any, **kwargs: Any) -> api.LLMCookieBridge:
        return original(*args, **kwargs, transport=transport([event('Hello')]))
    monkeypatch.setattr(api.LLMCookieBridge, 'create', create)
    monkeypatch.setenv('CHATGPT_SESSION_TOKEN', 'test-cookie')
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        exec(compile(code, 'README.md quick start', 'exec'), {'__name__': '__main__'})
    assert capsys.readouterr().out == 'Hello\nHello'
