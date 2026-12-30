from __future__ import annotations

import json

import httpx
import pytest

from llm_cookie_bridge import LLMCookieBridge


def _make_handler():
    """Return an httpx MockTransport handler for HuggingFace Chat flows."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path

        # Bootstrap: prime session
        if path == "/chat":
            return httpx.Response(200, text="<html>ok</html>")

        # Models list
        if path == "/chat/api/v2/models":
            return httpx.Response(
                200,
                json=[{"id": "meta-llama/Meta-Llama-3.1-70B-Instruct", "name": "Llama 3.1 70B"}],
            )

        # Create conversation
        if path == "/chat/conversation":
            return httpx.Response(200, json={"conversationId": "conv-hf-1"})

        # Get conversation messages (for root message id)
        if path == "/chat/api/v2/conversations/conv-hf-1":
            return httpx.Response(
                200,
                json={"messages": [{"id": "root-msg-1", "role": "system"}]},
            )

        # Streaming chat
        if path == "/chat/conversation/conv-hf-1":
            lines = [
                json.dumps({"type": "messageId", "messageId": "msg-1"}),
                json.dumps({"type": "stream", "token": "Hello "}),
                json.dumps({"type": "stream", "token": "from HF!"}),
                json.dumps({"type": "finalAnswer", "text": "Hello from HF!"}),
            ]
            body = "\n".join(lines) + "\n"
            return httpx.Response(200, text=body)

        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    return handler


@pytest.mark.asyncio
async def test_huggingface_bootstrap_and_stream() -> None:
    bridge = LLMCookieBridge.create(
        "huggingface",
        cookies={"hf-chat": "test-cookie-value"},
        transport=httpx.MockTransport(_make_handler()),
    )
    async with bridge:
        response = await bridge.chat("Hello!")

    assert "HF" in response.text
    assert response.conversation_id == "conv-hf-1"
    assert response.message_id == "msg-1"


@pytest.mark.asyncio
async def test_huggingface_custom_model() -> None:
    bridge = LLMCookieBridge.create(
        "huggingface",
        cookies={"hf-chat": "test-cookie-value"},
        transport=httpx.MockTransport(_make_handler()),
    )
    async with bridge:
        response = await bridge.chat("Hello!", model="mistralai/Mixtral-8x7B-Instruct-v0.1")

    assert response.text == "Hello from HF!"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("models", "expected_model"),
    [
        ([{"id": "test/active-model"}], "test/active-model"),
        ([], "meta-llama/Meta-Llama-3.1-70B-Instruct"),
    ],
)
async def test_huggingface_retries_only_model_discovery(
    models: list[dict[str, str]],
    expected_model: str,
) -> None:
    bootstrap_paths: list[str] = []
    delays: list[float] = []
    model_responses = iter(
        [
            httpx.Response(429, json={"error": "Too Many Requests"}),
            httpx.Response(200, json=models),
        ]
    )
    recorded_chat = _make_handler()

    async def sleep(delay: float) -> None:
        delays.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in {"/chat", "/chat/api/v2/models"}:
            assert request.method == "GET"
            assert "hf-chat=test-cookie-value" in request.headers["cookie"]
            bootstrap_paths.append(path)
        if path == "/chat/api/v2/models":
            assert request.headers["referer"] == "https://huggingface.co/chat"
            return next(model_responses)
        if path == "/chat/conversation":
            assert json.loads(request.content)["model"] == expected_model
        return recorded_chat(request)

    bridge = LLMCookieBridge.create(
        "huggingface",
        cookies={"hf-chat": "test-cookie-value"},
        transport=httpx.MockTransport(handler),
        verification_sleeper=sleep,
    )
    async with bridge:
        await bridge.refresh()
        response = await bridge.chat("Hello!")

    assert response.text == "Hello from HF!"
    assert bootstrap_paths == ["/chat", "/chat/api/v2/models", "/chat/api/v2/models"]
    assert len(delays) == 1
