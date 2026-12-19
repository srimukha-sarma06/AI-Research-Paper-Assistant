"""All DB access. Every method opens its own short transaction."""
import uuid

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from . import models as m


def _valid(paper_id: str) -> bool:
    try:
        uuid.UUID(paper_id)
        return True
    except ValueError:
        return False


class Repository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]):
        self.sessions = sessions

    # papers ---------------------------------------------------------------
    async def create_paper(self, filename: str, pdf_path: str | None = None) -> m.Paper:
        async with self.sessions.begin() as s:
            paper = m.Paper(filename=filename, pdf_path=pdf_path)
            s.add(paper)
        return paper

    async def get_paper(self, paper_id: str) -> m.Paper | None:
        if not _valid(paper_id):
            return None
        async with self.sessions() as s:
            return await s.get(m.Paper, paper_id)

    async def save_ingest(self, paper_id: str, title: str, sections, chunks) -> None:
        """`sections`: parser.Section list; `chunks`: chunker.Chunk list."""
        async with self.sessions.begin() as s:
            paper = await s.get(m.Paper, paper_id)
            paper.title, paper.n_chunks = title, len(chunks)
            await s.execute(delete(m.Section).where(m.Section.paper_id == paper_id))
            await s.execute(delete(m.Chunk).where(m.Chunk.paper_id == paper_id))
            s.add_all(m.Section(paper_id=paper_id, ordinal=i, kind=x.kind, title=x.title, page=x.page, text=x.text)
                      for i, x in enumerate(sections))
            s.add_all(m.Chunk(paper_id=paper_id, chunk_index=c.index, section_kind=c.section,
                              section_title=c.section_title, page=c.page, text=c.text) for c in chunks)

    async def get_chunks(self, paper_id: str) -> list[m.Chunk]:
        async with self.sessions() as s:
            rows = await s.scalars(select(m.Chunk).where(m.Chunk.paper_id == paper_id).order_by(m.Chunk.chunk_index))
            return list(rows)

    async def get_section_text(self, paper_id: str) -> dict[str, str]:
        """Section text joined per canonical kind (input for keyword extraction)."""
        async with self.sessions() as s:
            rows = await s.scalars(select(m.Section).where(m.Section.paper_id == paper_id).order_by(m.Section.ordinal))
            out: dict[str, str] = {}
            for r in rows:
                out[r.kind] = (out.get(r.kind, "") + "\n\n" + r.text).strip()
            return out

    # summary ---------------------------------------------------------------
    async def set_summary(self, paper_id: str, summary: dict, model: str) -> None:
        async with self.sessions.begin() as s:
            await s.merge(m.Summary(paper_id=paper_id, sections=summary["sections"], text=summary["text"], model=model))
            paper = await s.get(m.Paper, paper_id)
            paper.summary_status, paper.summary_error = "ready", None

    async def set_summary_failed(self, paper_id: str, error: str) -> None:
        async with self.sessions.begin() as s:
            paper = await s.get(m.Paper, paper_id)
            paper.summary_status, paper.summary_error = "failed", error

    async def get_summary(self, paper_id: str) -> m.Summary | None:
        async with self.sessions() as s:
            return await s.get(m.Summary, paper_id)

    # keyword queries -------------------------------------------------------
    async def save_queries(self, paper_id: str, queries) -> None:
        """`queries`: sets.Query list (with `.features` dict)."""
        async with self.sessions.begin() as s:
            await s.execute(delete(m.KeywordQuery).where(m.KeywordQuery.paper_id == paper_id))
            s.add_all(m.KeywordQuery(paper_id=paper_id, rank=i, terms=q.terms, quality=q.quality, features=q.features,
                                     arxiv_query=q.arxiv, youtube_query=q.youtube) for i, q in enumerate(queries))

    async def get_queries(self, paper_id: str) -> list[m.KeywordQuery]:
        async with self.sessions() as s:
            rows = await s.scalars(select(m.KeywordQuery).where(m.KeywordQuery.paper_id == paper_id)
                                   .order_by(m.KeywordQuery.rank))
            return list(rows)

    # lookups -----------------------------------------------------------------
    async def save_lookup(self, paper_id: str, source: str, items: list[dict]) -> None:
        async with self.sessions.begin() as s:
            await s.execute(delete(m.LookupResult).where(m.LookupResult.paper_id == paper_id,
                                                         m.LookupResult.source == source))
            s.add_all(m.LookupResult(paper_id=paper_id, source=source, rank=i, item=it) for i, it in enumerate(items))

    async def get_lookup(self, paper_id: str, source: str) -> list[dict] | None:
        async with self.sessions() as s:
            rows = list(await s.scalars(select(m.LookupResult).where(
                m.LookupResult.paper_id == paper_id, m.LookupResult.source == source).order_by(m.LookupResult.rank)))
        return [r.item for r in rows] if rows else None

    # Q&A ---------------------------------------------------------------------
    async def start_qa(self, paper_id: str, question: str) -> int:
        """Record a question as pending; the answer is filled in when the background job finishes."""
        async with self.sessions.begin() as s:
            row = m.QAHistory(paper_id=paper_id, question=question, answer="", sources=[], sections_searched=[],
                              latency_ms=0, status="pending")
            s.add(row)
            await s.flush()
            return row.id

    async def finish_qa(self, qa_id: int, result: dict, latency_ms: int) -> None:
        async with self.sessions.begin() as s:
            row = await s.get(m.QAHistory, qa_id)
            row.answer, row.sources, row.sections_searched = result["answer"], result["sources"], result["sections_searched"]
            row.latency_ms, row.status, row.error = latency_ms, "done", None

    async def fail_qa(self, qa_id: int, error: str) -> None:
        async with self.sessions.begin() as s:
            row = await s.get(m.QAHistory, qa_id)
            row.status, row.error = "failed", error[:500]

    async def add_qa(self, paper_id: str, question: str, result: dict, latency_ms: int) -> None:
        """Record an already-answered question."""
        qa_id = await self.start_qa(paper_id, question)
        await self.finish_qa(qa_id, result, latency_ms)

    async def list_qa(self, paper_id: str, limit: int = 50) -> list[m.QAHistory]:
        async with self.sessions() as s:
            rows = await s.scalars(select(m.QAHistory).where(m.QAHistory.paper_id == paper_id)
                                   .order_by(m.QAHistory.asked_at.desc(), m.QAHistory.id.desc()).limit(limit))
            return list(rows)
