from types import SimpleNamespace as NS

from backend.services.keywords.sets import Query
from backend.services.rag.chunker import Chunk
from backend.services.rag.parser import Section


async def test_paper_lifecycle(repo):
    p = await repo.create_paper("a.pdf")
    assert (await repo.get_paper(p.id)).summary_status == "pending"
    assert await repo.get_paper("not-a-uuid") is None

    secs = [Section("Abstract", "abstract", "A text", 1), Section("Method", "method", "M1", 2), Section("More", "method", "M2", 3)]
    chunks = [Chunk(f"{p.id}:{i}", p.id, "method", "Method", i, 2, f"chunk {i}") for i in range(3)]
    await repo.save_ingest(p.id, "Title", secs, chunks)
    assert (await repo.get_paper(p.id)).title == "Title"
    assert [c.text for c in await repo.get_chunks(p.id)] == ["chunk 0", "chunk 1", "chunk 2"]
    assert (await repo.get_section_text(p.id))["method"] == "M1\n\nM2"

    await repo.save_ingest(p.id, "Title", secs, chunks[:1])              # re-ingest replaces, not duplicates
    assert len(await repo.get_chunks(p.id)) == 1

    await repo.set_summary(p.id, {"sections": {"Method": "- x"}, "text": "# T"}, "m1")
    assert (await repo.get_paper(p.id)).summary_status == "ready"
    await repo.set_summary(p.id, {"sections": {"Method": "- y"}, "text": "# T2"}, "m1")   # upsert
    assert (await repo.get_summary(p.id)).text == "# T2"


async def test_queries_lookups_and_history(repo):
    p = await repo.create_paper("b.pdf")
    qs = [Query(["graph", "affinity"], 0.7, "graph affinity", "graph explained", {"salience": 0.9}),
          Query(["rmse"], 0.5, "rmse", "rmse explained", {})]
    await repo.save_queries(p.id, qs)
    got = await repo.get_queries(p.id)
    assert [q.terms for q in got] == [["graph", "affinity"], ["rmse"]] and got[0].features["salience"] == 0.9

    assert await repo.get_lookup(p.id, "arxiv") is None
    await repo.save_lookup(p.id, "arxiv", [{"url": "u1", "hits": 2}, {"url": "u2", "hits": 1}])
    await repo.save_lookup(p.id, "youtube", [{"video_id": "v"}])
    assert [i["url"] for i in await repo.get_lookup(p.id, "arxiv")] == ["u1", "u2"]
    await repo.save_lookup(p.id, "arxiv", [{"url": "u3", "hits": 1}])   # refresh replaces
    assert [i["url"] for i in await repo.get_lookup(p.id, "arxiv")] == ["u3"]

    for i in range(3):
        await repo.add_qa(p.id, f"q{i}", {"answer": "a", "sources": [{"n": 1}], "sections_searched": "all"}, 10 + i)
    assert [r.question for r in await repo.list_qa(p.id, 2)] == ["q2", "q1"]     # newest first
