"""Guards against runaway LLM calls (a looping small model once blocked Ollama for minutes at a time)."""
import asyncio
import json

import httpx
import pytest

from backend.services.keywords.sets import generate_queries, llm_sets
from backend.services.keywords.candidates import Candidate
from backend.services.rag import config, llm
from backend.services.rag.llm import OllamaClient, OpenAIClient


def _mock(monkeypatch, handler):
    real = httpx.AsyncClient
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))


async def test_ollama_always_caps_output_and_json_mode_is_forwarded(monkeypatch):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"message": {"content": "{}"}})

    _mock(monkeypatch, handler)
    c = OllamaClient(url="http://o", model="m")
    await c.chat("s", "u")                                   # no cap given by the caller
    await c.chat("s", "u", max_tokens=40, json_mode=True)
    assert seen[0]["options"]["num_predict"] == config.LLM_DEFAULT_MAX_TOKENS and "format" not in seen[0]
    assert seen[1]["options"]["num_predict"] == 40 and seen[1]["format"] == "json"


async def test_openai_always_caps_and_drops_response_format_if_rejected(monkeypatch):
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported parameter: response_format"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    _mock(monkeypatch, handler)
    await OpenAIClient(api_key="k").chat("s", "u", json_mode=True)
    assert seen[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in seen[-1] and seen[-1]["max_completion_tokens"] == config.LLM_DEFAULT_MAX_TOKENS


class HangingLLM:
    model = "hang"

    async def chat(self, *a, **k):
        await asyncio.sleep(3600)


async def test_keyword_llm_call_times_out_and_falls_back(monkeypatch):
    monkeypatch.setattr(config, "KEYWORD_LLM_TIMEOUT", 0.2)
    cands = [Candidate("graph neural network", 1.0), Candidate("binding affinity", 0.9)]
    assert await asyncio.wait_for(llm_sets(HangingLLM(), cands), timeout=5) == []   # no sets, and no hang


async def test_lookup_keywords_still_produced_when_llm_hangs(monkeypatch):
    from backend.services.rag.embeddings import Embedder
    monkeypatch.setattr(config, "KEYWORD_LLM_TIMEOUT", 0.2)
    sections = {"abstract": "GraphLoom predicts protein binding affinity with graph neural networks. " * 4,
                "method": "Message passing over atoms and bonds. Contrastive pretraining improves binding affinity. " * 4}
    qs = await asyncio.wait_for(generate_queries("GraphLoom", sections, Embedder(), llm=HangingLLM()), timeout=60)
    assert qs


class ScriptedLLM:
    model = "scripted"

    def __init__(self, raw):
        self.raw = raw

    async def chat(self, *a, **k):
        return self.raw


CANDS = [Candidate(p, 1.0) for p in ("schmidhuber", "vae", "vizdoom", "mdn-rnn", "rnn", "latent vector")]


async def test_truncated_repetitive_json_still_yields_the_complete_sets():
    raw = ('{"sets": [["schmidhuber", "vae"], ["vizdoom", "mdn-rnn", "rnn"], ["vae", "latent vector"], '
           '["vae", "latent vector"], ["vae", "latent vector"], ["vae", "late')           # cut off by the token cap
    sets = await llm_sets(ScriptedLLM(raw), CANDS)
    assert sets == [["schmidhuber", "vae"], ["vizdoom", "mdn-rnn", "rnn"], ["vae", "latent vector"]]   # no duplicates


async def test_invented_phrases_and_garbage_are_dropped():
    assert await llm_sets(ScriptedLLM('{"sets": [["not a candidate", "also invented"], ["vae", "rnn"]]}'), CANDS) == [["vae", "rnn"]]
    assert await llm_sets(ScriptedLLM("sorry, I cannot help with that"), CANDS) == []
