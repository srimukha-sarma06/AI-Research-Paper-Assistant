"""End to end through the FastAPI app with a real Postgres, a stub LLM and fake MCP clients."""
import httpx
import pytest
import pytest_asyncio

from backend import deps
from backend.main import app
from backend.routes import arxiv as arxiv_route
from backend.services.rag import pipeline as P
from tests.sample_paper import build_pdf


class StubLLM:
    model = "stub"

    async def chat(self, system, user, max_tokens=None, **kw):
        return "- stub [1]"


class FakeClient:
    calls = 0

    async def search_queries(self, queries, top_k=5):
        FakeClient.calls += 1
        return [{"title": "T", "url": "u", "hits": len(queries), "score": 1.0, "matched_queries": [q["query"] for q in queries]}]


@pytest_asyncio.fixture(loop_scope="module")
async def client(repo, monkeypatch):
    monkeypatch.setattr(deps, "_repo", repo)
    monkeypatch.setattr(P, "_pipeline", P.RAGPipeline(llm=StubLLM(), persist_dir=None))
    monkeypatch.setattr(arxiv_route, "client", FakeClient())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        yield c


async def test_full_flow(client, tmp_path, monkeypatch):
    monkeypatch.setattr("backend.routes.summary.PDF_DIR", str(tmp_path))
    r = await client.post("/summary/upload", files={"file": ("p.pdf", build_pdf(), "application/pdf")})
    assert r.status_code == 200
    pid = r.json()["paper_id"]
    assert (tmp_path / f"{pid}.pdf").exists()

    s = (await client.get(f"/summary/{pid}")).json()
    assert s["status"] == "ready" and "Method" in s["summary"]["sections"]
    names = list(s["summary"]["sections"])
    assert names == sorted(names, key=["Abstract", "Introduction", "Related Work", "Method", "Experimental Setup",
                                       "Results", "Conclusion"].index)

    # survive a "restart": drop the in-memory index, the query route must rebuild it from the DB
    P._pipeline.indexes._indexes.clear()
    a = (await client.post(f"/query/{pid}", json={"question": "Which optimizer was used?"})).json()
    assert a["sources"] and a["answer"] == "- stub [1]"
    hist = (await client.get(f"/query/{pid}/history")).json()
    assert [h["question"] for h in hist] == ["Which optimizer was used?"]

    first = (await client.get(f"/arxiv/{pid}")).json()
    assert 3 <= len(first["queries"]) <= 5 and first["results"][0]["hits"] == len(first["queries"])
    await client.get(f"/arxiv/{pid}")
    assert FakeClient.calls == 1                        # second call served from the DB cache
    await client.get(f"/arxiv/{pid}?refresh=true")
    assert FakeClient.calls == 2


async def test_unknown_and_invalid_ids(client):
    for path in ("/summary/not-a-uuid", "/arxiv/00000000-0000-0000-0000-000000000000"):
        assert (await client.get(path)).status_code == 404
    assert (await client.post("/summary/upload", files={"file": ("x.txt", b"x", "text/plain")})).status_code == 400


async def test_query_runs_in_the_background_and_is_saved(client, tmp_path, monkeypatch):
    monkeypatch.setattr("backend.routes.summary.PDF_DIR", str(tmp_path))
    pid = (await client.post("/summary/upload", files={"file": ("p.pdf", build_pdf(), "application/pdf")})).json()["paper_id"]

    r = (await client.post(f"/query/{pid}?wait=false", json={"question": "Which optimizer was used?"})).json()
    assert r["status"] == "pending"
    # the background task has run by the time the (in-process) response is complete
    hist = (await client.get(f"/query/{pid}/history")).json()
    assert [h["status"] for h in hist] == ["done"] and hist[0]["answer"] == "- stub [1]" and hist[0]["sources"]
    assert hist[0]["id"] == r["id"]


async def test_failed_background_answer_is_recorded_not_lost(client, tmp_path, monkeypatch):
    monkeypatch.setattr("backend.routes.summary.PDF_DIR", str(tmp_path))
    pid = (await client.post("/summary/upload", files={"file": ("p.pdf", build_pdf(), "application/pdf")})).json()["paper_id"]

    async def boom(*a, **k):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(P._pipeline, "ask", boom)
    await client.post(f"/query/{pid}?wait=false", json={"question": "q"})
    h = (await client.get(f"/query/{pid}/history")).json()[0]
    assert h["status"] == "failed" and "model exploded" in h["error"]


async def test_old_pending_answer_is_reported_as_interrupted(client, repo, tmp_path, monkeypatch):
    monkeypatch.setattr("backend.routes.summary.PDF_DIR", str(tmp_path))
    pid = (await client.post("/summary/upload", files={"file": ("p.pdf", build_pdf(), "application/pdf")})).json()["paper_id"]
    from sqlalchemy import update
    from database.models import QAHistory
    qa_id = await repo.start_qa(pid, "lost question")
    async with repo.sessions.begin() as s:
        await s.execute(update(QAHistory).where(QAHistory.id == qa_id).values(asked_at=QAHistory.asked_at.op("-")(__import__("sqlalchemy").text("interval '1 hour'"))))
    h = next(x for x in (await client.get(f"/query/{pid}/history")).json() if x["id"] == qa_id)
    assert h["status"] == "failed" and "Interrupted" in h["error"]
