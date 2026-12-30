import pytest

from llm_cookie_bridge.exceptions import ParseError
from llm_cookie_bridge.providers.base import _validated_base_url
from llm_cookie_bridge.utils import parse_cookie_header


def test_spacing_quotes_and_duplicates():
    assert parse_cookie_header('  a = first ; token = "a;b=c" ; a=last  ') == {
        'a': 'last', 'token': '"a;b=c"'
    }


def test_long_value():
    value = 'x' * 100000
    assert parse_cookie_header('token=' + value) == {'token': value}


@pytest.mark.parametrize('header', [
    'session=secret; Path=/; Domain=evil.example; Expires=Wed, 21 Oct 2030 07:28:00 GMT; Secure; HttpOnly',
    'session=secret\r\nInjected: yes', 'session=secreté', 'session=secret\x00', '=secret',
    'session="unterminated', 'session=secret; broken',
])
def test_invalid_headers_raise_without_echoing_secrets(header):
    with pytest.raises(ParseError) as exc:
        parse_cookie_header(header)
    assert 'secret' not in str(exc.value)


def test_provider_host_case_and_trailing_dot():
    assert _validated_base_url('https://example.com', 'https://EXAMPLE.COM', False) == 'https://EXAMPLE.COM'
    with pytest.raises(ValueError):
        _validated_base_url('https://example.com', 'https://EXAMPLE.COM.', False)
    with pytest.raises(ValueError):
        _validated_base_url('https://example.com', 'https://example.com.evil.test', False)


def test_quoted_delimiters_remain_quoted_on_wire():
    import httpx

    cookies = parse_cookie_header('token="a;b=c"')
    with httpx.Client(cookies=cookies) as client:
        request = client.build_request("GET", "https://example.com")
    assert request.headers["cookie"] == 'token="a;b=c"'
