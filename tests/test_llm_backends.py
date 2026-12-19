"""LLM backend selection and the OpenAI client, with HTTP mocked (no key, no network needed)."""
import json

import httpx
import pytest

from backend.services.rag import config, llm
from backend.services.rag.llm import OllamaClient, OpenAIClient, get_llm


def _mock(monkeypatch, handler):
    real = httpx.AsyncClient
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))


async def test_openai_request_shape_and_auth(monkeypatch):
    seen = {}

    def handler(req: httpx.Request):
        seen["auth"], seen["url"], seen["body"] = req.headers["authorization"], str(req.url), json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "  hello  "}}]})

    _mock(monkeypatch, handler)
    out = await OpenAIClient(api_key="sk-test", model="m1", base_url="http://x/v1/").chat("sys", "usr", max_tokens=50)
    assert out == "hello"
    assert seen["auth"] == "Bearer sk-test" and seen["url"] == "http://x/v1/chat/completions"
    b = seen["body"]
    assert b["model"] == "m1" and b["temperature"] == 0 and b["seed"] == config.LLM_SEED
    assert b["max_completion_tokens"] == 50 and "max_tokens" not in b
    assert [m["role"] for m in b["messages"]] == ["system", "user"]


async def test_openai_without_key_fails_clearly_and_errors_do_not_leak_the_key(monkeypatch):
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        await OpenAIClient(api_key="").chat("s", "u")

    _mock(monkeypatch, lambda req: httpx.Response(401, json={"error": "bad key"}))
    with pytest.raises(httpx.HTTPStatusError) as e:
        await OpenAIClient(api_key="sk-secret-123").chat("s", "u")
    assert "sk-secret-123" not in str(e.value)


async def test_ollama_request_shape(monkeypatch):
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"message": {"content": "hi"}})

    _mock(monkeypatch, handler)
    assert await OllamaClient(url="http://o", model="q").chat("s", "u", max_tokens=9) == "hi"
    assert seen["body"]["options"] == {"temperature": 0, "seed": config.LLM_SEED, "num_predict": 9}


def test_auto_prefers_local_ollama_then_openai_then_reports_ollama(monkeypatch):
    monkeypatch.setattr(config, "LLM_BACKEND", "auto")
    monkeypatch.setattr(OllamaClient, "ready", lambda self: True)
    assert get_llm().name == "ollama"

    monkeypatch.setattr(OllamaClient, "ready", lambda self: False)
    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-x")
    assert get_llm().name == "openai"

    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    assert get_llm().name == "ollama"                      # nothing available: fail with the local error


def test_explicit_backend_and_validation(monkeypatch):
    assert get_llm("openai").name == "openai" and get_llm("ollama").name == "ollama"
    with pytest.raises(ValueError):
        get_llm("nonsense")


def _server(reject: set[str]):
    """A fake server that answers 400 whenever the request contains a parameter in `reject`."""
    calls = []

    def handler(req):
        body = json.loads(req.content)
        calls.append(body)
        bad = next((p for p in reject if p in body), None)
        if bad:
            return httpx.Response(400, json={"error": {"message": f"Unsupported parameter: '{bad}' is not supported."}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    return handler, calls


async def test_falls_back_to_max_tokens_for_servers_that_only_know_it(monkeypatch):
    handler, calls = _server({"max_completion_tokens"})
    _mock(monkeypatch, handler)
    client = OpenAIClient(api_key="k")
    assert await client.chat("s", "u", max_tokens=7) == "ok"
    assert "max_completion_tokens" in calls[0] and calls[1]["max_tokens"] == 7 and "max_completion_tokens" not in calls[1]
    await client.chat("s", "u", max_tokens=7)
    assert len(calls) == 3 and "max_tokens" in calls[2]          # the working choice is remembered


async def test_swaps_the_other_way_and_drops_fixed_parameters(monkeypatch):
    handler, calls = _server({"max_tokens", "temperature", "seed"})   # a reasoning-model-like server
    _mock(monkeypatch, handler)
    client = OpenAIClient(api_key="k")
    client._limit_param = "max_tokens"                                  # e.g. forced by a previous fallback
    assert await client.chat("s", "u", max_tokens=5) == "ok"
    last = calls[-1]
    assert last["max_completion_tokens"] == 5 and not {"max_tokens", "temperature", "seed"} & set(last)


async def test_unrelated_400_is_raised_not_retried_forever(monkeypatch):
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(400, json={"error": {"message": "context length exceeded"}})

    _mock(monkeypatch, handler)
    with pytest.raises(httpx.HTTPStatusError):
        await OpenAIClient(api_key="k").chat("s", "u", max_tokens=5)
    assert len(calls) == 1
