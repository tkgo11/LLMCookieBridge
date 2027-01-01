import httpx
import pytest

from llm_cookie_bridge.sse import iter_sse
from llm_cookie_bridge.providers._common import iter_jsonl, iter_sse_json


class Chunks(httpx.AsyncByteStream):
    def __init__(self, *chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


def response(*chunks):
    return httpx.Response(200, stream=Chunks(*chunks))


async def events(*chunks):
    return [event async for event in iter_sse(response(*chunks))]


@pytest.mark.parametrize('ending', [b'\n', b'\r\n', b'\r'])
async def test_fields_and_line_endings(ending):
    stream = ending.join([b'\xef\xbb\xbf: keep-alive', b'unknown: ignored', b'data: first', b'data:', b'data', b'data: last', b'', b''])
    result = await events(stream)
    assert len(result) == 1
    assert result[0].data == 'first\n\n\nlast'


async def test_bom_before_first_field():
    result = await events(b'\xef\xbb\xbfdata: hello\n\n')
    assert [e.data for e in result] == ['hello']


async def test_empty_data_is_dispatched_and_preserved():
    result = await events(b'data:\n\ndata\n\ndata:\ndata: text\n\n')
    assert [event.data for event in result] == ['', '', '\ntext']


async def test_ids_and_retry_are_per_event():
    result = await events(b'id: first\nretry: 123\ndata: one\n\nid: bad\x00id\nretry: -1\ndata: two\n\nretry: nope\ndata: three\n\nretry: +2\ndata: four\n\n')
    assert [(e.id, e.retry) for e in result] == [('first', 123), (None, None), (None, None), (None, None)]


async def test_boundary_and_eof():
    reached_boundary = False

    class Guarded(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal reached_boundary
            yield b'data: one\n'
            reached_boundary = True
            yield b'\ndata: two\n\ndata: three'

    iterator = iter_sse(httpx.Response(200, stream=Guarded()))
    first = await anext(iterator)
    assert reached_boundary
    assert [first.data] + [e.data async for e in iterator] == ['one', 'two', 'three']


async def test_split_utf8():
    result = await events(b'data: \xe2', b'\x82\xac\n\n')
    assert result[0].data == '€'


async def test_json_done_and_provider_error_passthrough():
    result = [obj async for obj in iter_sse_json(response(b': ping\ndata: {"error": {"message": "bad"}}\n\ndata: [DONE]\n\ndata: {"late": true}\n\n'))]
    assert result == [{'error': {'message': 'bad'}}]


async def test_invalid_json_warns_and_stream_continues():
    with pytest.warns(RuntimeWarning, match="Invalid JSON in SSE data"):
        result = [obj async for obj in iter_sse_json(response(b'data: {broken}\n\ndata: {"ok": true}\n\n'))]
    assert result == [{"ok": True}]


@pytest.mark.parametrize('kind', ['line', 'stream'])
async def test_shared_parser_rejects_oversized_response_and_closes(kind):
    from llm_cookie_bridge._limits import MAX_SSE_LINE_BYTES, MAX_STREAM_BYTES
    from llm_cookie_bridge.exceptions import ParseError
    from llm_cookie_bridge.sse import iter_lines

    chunks = ([b'x' * (MAX_SSE_LINE_BYTES + 1)] if kind == 'line'
              else [(b'x' * (MAX_SSE_LINE_BYTES - 1) + b'\n')] * (MAX_STREAM_BYTES // MAX_SSE_LINE_BYTES) + [b'x'])
    stream = Chunks(*chunks)
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, stream=stream)
    )) as client:
        response = await client.send(client.build_request('GET', 'https://example.test'), stream=True)
        with pytest.raises(ParseError, match='byte limit'):
            async for _ in iter_lines(response):
                pass
        assert response.is_closed


async def test_split_crlf_and_fragmented_utf8():
    from llm_cookie_bridge.sse import iter_lines

    result = [line async for line in iter_lines(response(b'\xe2', b'\x82', b'\xac\r', b'\nnext\r', b'end\n'))]
    assert result == ['€', 'next', 'end']


async def test_early_termination_does_not_read_later_chunks():
    from llm_cookie_bridge.sse import iter_lines

    class Guarded(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'first\n'
            raise AssertionError('read beyond requested line')

    resp = response()
    resp.stream = Guarded()
    iterator = iter_lines(resp)
    assert await anext(iterator) == 'first'
    await iterator.aclose()
    await resp.aclose()


@pytest.mark.parametrize('parser,payload,expected', [
    (iter_sse_json, b'data: [DONE]\r', []),
    (iter_sse_json, b'data: {"x":1}\r', [{'x': 1}]),
    (iter_jsonl, b'{"x":1}\r', [{'x': 1}]),
])
async def test_cr_terminated_provider_line_does_not_wait_for_more_data(parser, payload, expected):
    class Guarded(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield payload
            raise AssertionError('read past CR-terminated line')

    resp = httpx.Response(200, stream=Guarded())
    iterator = parser(resp)
    if expected:
        assert await anext(iterator) == expected[0]
    else:
        with pytest.raises(StopAsyncIteration):
            await anext(iterator)
    await iterator.aclose()
    await resp.aclose()


@pytest.mark.parametrize('chunks', [
    (b'first\r\nsecond\r\nthird\n',),
    (b'first\r', b'\nsecond\r', b'\nthird\n'),
])
async def test_crlf_does_not_emit_extra_lines(chunks):
    from llm_cookie_bridge.sse import iter_lines

    assert [line async for line in iter_lines(response(*chunks))] == ['first', 'second', 'third']
