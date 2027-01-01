from llm_cookie_bridge.redaction import redact
import httpx
import pytest

from llm_cookie_bridge._limits import MAX_ERROR_SNIPPET_BYTES, MAX_SSE_LINE_BYTES, MAX_STREAM_BYTES
from llm_cookie_bridge.exceptions import ParseError, ProviderResponseError
from llm_cookie_bridge import sse
from llm_cookie_bridge.providers import _common
from llm_cookie_bridge.providers.base import BaseProvider


class Provider(BaseProvider):
    default_base_url = "https://example.com"

    async def refresh(self, force=False):
        pass

    async def stream_chat(self, message, **kwargs):
        yield


class Body(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.read_count = 0
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            self.read_count += 1
            yield chunk

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("parser", [_common.iter_sse_json, _common.iter_jsonl])
async def test_oversized_line_rejected_before_end(parser):
    stream = Body([b'x' * MAX_SSE_LINE_BYTES, b'x', b'never read'])
    response = httpx.Response(200, stream=stream)
    with pytest.raises(ParseError):
        _ = [item async for item in parser(response)]
    assert stream.read_count == 2


@pytest.mark.parametrize("parser", [_common.iter_sse_json, _common.iter_jsonl])
async def test_stream_total_includes_skipped_lines_and_delimiters(parser, monkeypatch):
    monkeypatch.setattr(sse, "MAX_STREAM_BYTES", 8)
    response = httpx.Response(200, stream=Body([b'bad\r\n', b'bad\n']))
    with pytest.raises(ParseError):
        _ = [item async for item in parser(response)]


@pytest.mark.parametrize("parser,data", [(_common.iter_sse_json, b'data: {"x":1}\r\n\r\ndata: [DONE]\n'), (_common.iter_jsonl, b'{"x":1}\r\n')])
async def test_normal_stream(parser, data):
    response = httpx.Response(200, stream=Body([bytes([c]) for c in data]))
    assert [item async for item in parser(response)] == [{"x": 1}]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("retry", [False, True])
async def test_error_body_bounded_and_closed(streaming, retry):
    body = Body([b'a' * MAX_ERROR_SNIPPET_BYTES, b'never read'])
    calls = 0
    def handler(request):
        nonlocal calls
        calls += 1
        if retry and calls == 1:
            return httpx.Response(401, stream=Body([b'auth']))
        return httpx.Response(500, stream=body)
    # Bounded transient retries for 429/5xx are covered by tests/test_http_retry.py; disable
    # them here so this test pins error-body bounding and auth recovery only.
    async with Provider(transport=httpx.MockTransport(handler), retry_max_attempts=1) as provider:
        async def recover():
            pass
        provider._recover_auth = recover
        with pytest.raises(ProviderResponseError) as error:
            if streaming:
                async with provider.stream_request('GET', '/'):
                    pass
            else:
                await provider.request('GET', '/')
    assert error.value.message == redact('a' * 500)
    assert body.closed and body.read_count == 1
    assert calls == (2 if retry else 1)


async def test_success_body_limit_and_normal_response(monkeypatch):
    import llm_cookie_bridge.providers.base as base
    monkeypatch.setattr(base, 'DEFAULT_MAX_RESPONSE_BYTES', 4)
    bodies = iter([Body([b'1234']), Body([b'1234', b'5'])])
    async with Provider(transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=next(bodies)))) as provider:
        response = await provider.request('GET', '/')
        assert response.text == '1234'
        with pytest.raises(ParseError):
            await provider.request('GET', '/')


@pytest.mark.parametrize('parser', [_common.iter_sse_json, _common.iter_jsonl])
async def test_oversized_line_after_cr_is_rejected_and_closed(parser):
    stream = Body([b'ignored\r', b'\n' + b'x' * (MAX_SSE_LINE_BYTES + 1)])
    response = httpx.Response(200, stream=stream)
    with pytest.raises(ParseError, match='line exceeds byte limit'):
        _ = [item async for item in parser(response)]
    assert response.is_closed and stream.closed
