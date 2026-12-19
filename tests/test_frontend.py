"""Streamlit pages driven with AppTest against a faked API module."""
import sys
import types
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
PAPER = {"id": "p1", "title": "GraphLoom", "filename": "g.pdf", "sections": ["abstract", "method"]}


@pytest.fixture
def fake_api(monkeypatch):
    api = types.ModuleType("api")
    api.APIError = type("APIError", (Exception,), {})
    api.calls = []
    api.health = lambda: True
    api.get_summary = lambda pid: {"status": "ready", "error": None,
                                   "summary": {"title": "GraphLoom", "sections": {"Method": "- uses GNNs"}, "text": ""}}
    api.log = []                     # saved Q&A, newest first, like GET /query/{id}/history

    def ask_async(pid, q):
        api.log.insert(0, {"id": len(api.log) + 1, "question": q, "status": "pending", "error": None, "answer": "",
                           "sources": []})
        return {"id": len(api.log), "status": "pending"}

    api.ask_async = ask_async
    api.history = lambda pid: list(api.log)

    def lookup(source, pid, refresh=False):
        api.calls.append((source, pid))
        q = [{"query": "graph affinity", "quality": 0.7, "terms": [], "features": {}}]
        if source == "arxiv":
            return {"queries": q, "results": [{"title": "A paper", "authors": ["X", "Y"], "published": "2024-01-01T00:00:00",
                                               "abstract": "abs", "url": "http://arxiv.org/abs/1", "hits": 1}]}
        return {"queries": q, "results": [{"title": "A video", "channel": "Ch", "description": "d",
                                           "url": "https://www.youtube.com/watch?v=abc", "hits": 1}]}

    api.lookup = lookup
    monkeypatch.setitem(sys.modules, "api", api)
    monkeypatch.delitem(sys.modules, "lookup_page", raising=False)   # must re-import against this fake
    return api


def test_main_page_empty_state(fake_api):
    at = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=20).run()
    assert not at.exception and any("Upload a paper" in i.value for i in at.info)


def test_summary_and_chat(fake_api):
    at = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=20)
    at.session_state["paper"] = PAPER
    at.run()
    assert not at.exception
    assert any(s.value == "Method" for s in at.subheader)
    assert fake_api.calls == []                      # no lookup until the user clicks
    at.chat_input[0].set_value("Which optimizer?").run()
    assert not at.exception
    texts = [m.markdown[0].value for m in at.chat_message]
    assert texts[0] == "Which optimizer?" and "Working on it" in texts[1]      # queued, shown as pending


def test_answer_finished_while_away_is_shown_on_return(fake_api):
    """The user asks, leaves for another page (script stops), and the backend finishes meanwhile."""
    fake_api.log.insert(0, {"id": 1, "question": "Which optimizer?", "status": "done", "error": None,
                            "answer": "AdamW [1]", "sources": [{"n": 1, "section": "Method", "page": 2, "text": "AdamW used"}]})
    at = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=20)
    at.session_state["paper"] = PAPER
    at.run()
    texts = [m.markdown[0].value for m in at.chat_message]
    assert texts == ["Which optimizer?", "AdamW [1]"] and any("Sources" in e.label for e in at.expander)


def test_failed_answer_shows_the_error(fake_api):
    fake_api.log.insert(0, {"id": 1, "question": "q", "status": "failed", "error": "LLM backend error", "answer": "",
                            "sources": []})
    at = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=20)
    at.session_state["paper"] = PAPER
    at.run()
    assert any("LLM backend error" in e.value for e in at.error)


@pytest.mark.parametrize("page,source", [("1_Related_Papers.py", "arxiv"), ("2_Related_Videos.py", "youtube")])
def test_lookup_pages_search_only_when_opened(fake_api, page, source):
    at = AppTest.from_file(str(FRONTEND / "pages" / page), default_timeout=20)
    at.session_state["paper"] = PAPER
    at.run()
    assert not at.exception and fake_api.calls == [(source, "p1")]
    at.run()                                          # a rerun is served from the session cache
    assert fake_api.calls == [(source, "p1")]


def test_lookup_page_without_paper(fake_api):
    at = AppTest.from_file(str(FRONTEND / "pages" / "1_Related_Papers.py"), default_timeout=20).run()
    assert fake_api.calls == [] and any("No paper" in w.value for w in at.warning)
