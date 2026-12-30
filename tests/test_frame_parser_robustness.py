import random

import pytest

from llm_cookie_bridge.utils import compute_delta, nested_get, parse_length_prefixed_json_frames


def frame(payload):
    return f"{len(payload.encode('utf-16-le')) // 2}\n{payload}"


@pytest.mark.parametrize(('data', 'expected', 'rest'), [
    (")]}'\n" + frame('[1,2]') + '  ' + frame('{"x":1}') + '\n', [1, 2, {"x": 1}], ''),
    ('  ' + ")]}'" + frame('"😀e\u0301"'), ['😀e\u0301'], ''),
    ('0\n' + frame('true'), [True], ''),
    (frame('bad') + frame('{"ok":true}'), [{"ok": True}], ''),
    (frame('null') + ' junk', [None], 'junk'),
    ('-1\n{}', [], '-1\n{}'),
    ('abc\n{}', [], 'abc\n{}'),
    ('9' * 5000 + '\n{}', [], '9' * 5000 + '\n{}'),
    ('16777217\n{}', [], '16777217\n{}'),
    ('4\n{}', [], '4\n{}'),
    ('1\n😀', [], '1\n😀'),
    (')]}', [], ')]}'),
])
def test_frames(data, expected, rest):
    assert parse_length_prefixed_json_frames(data) == (expected, rest)


def test_random_chunk_boundaries():
    payloads = ['[1,2]', '{"emoji":"😀", "accent":"e\u0301"}', 'null', '[]', '"end"']
    stream = ")]}'\n" + ' \n'.join(map(frame, payloads)) + '\n'
    expected, rest = parse_length_prefixed_json_frames(stream)
    assert expected == [1, 2, {"emoji": "😀", "accent": "e\u0301"}, None, 'end']
    assert rest == ''
    for seed in range(200):
        rng = random.Random(seed)
        remaining = ''
        actual = []
        pos = 0
        while pos < len(stream):
            end = min(len(stream), pos + rng.randint(1, 9))
            found, remaining = parse_length_prefixed_json_frames(remaining + stream[pos:end])
            actual.extend(found)
            pos = end
        assert (actual, remaining) == (expected, '')


@pytest.mark.parametrize(('current', 'previous', 'expected'), [
    ('abcabc!', 'abc', 'abc!'), ('abc', 'abc', ''), ('hello', '', 'hello'),
    ('new abc end', 'abc', 'new abc end'), ('abXde', 'abcde', 'abXde'),
    ('', 'old', ''),
])
def test_delta(current, previous, expected):
    assert compute_delta(current, previous) == expected


@pytest.mark.parametrize(('data', 'path', 'expected'), [
    ([1, 2], [-1], 2), ([1, 2], [-3], 'missing'),
    ({'1': 'one'}, [1], 'one'), ([1, 2], [True], 'missing'),
    ({'True': 'yes'}, [True], 'missing'), ({'a': None}, ['a'], 'missing'),
    ({'a': 0}, ['a'], 0), ({'a': []}, ['a', 0], 'missing'),
    ({'a': 1}, [], {'a': 1}),
])
def test_nested_get(data, path, expected):
    assert nested_get(data, path, 'missing') == expected
