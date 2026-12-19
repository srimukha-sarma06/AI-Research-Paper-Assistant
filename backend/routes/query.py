import time
from datetime import datetime, timezone

import httpx
from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from backend.deps import get_repo
from backend.services.rag import config
from backend.services.rag.chunker import Chunk
from backend.services.rag.pipeline import get_pipeline

router = APIRouter(prefix="/query", tags=["query"])


class Question(BaseModel):
    question: str


async def _ensure_index(paper_id: str):
    """After a restart the index is gone from memory: rebuild it from the stored chunks."""
    pipe = get_pipeline()
    if pipe.indexes.get(paper_id) is None:
        rows = await get_repo().get_chunks(paper_id)
        chunks = [Chunk(f"{paper_id}:{r.chunk_index}", paper_id, r.section_kind, r.section_title, r.chunk_index,
                        r.page, r.text) for r in rows]
        await run_in_threadpool(pipe.ensure_index, paper_id, chunks)


async def _answer_job(paper_id: str, qa_id: int, question: str) -> dict:
    """Answer one stored question and save the outcome. Runs independently of the HTTP request that started it,
    so leaving the page (or closing the browser) does not cancel it."""
    repo, start = get_repo(), time.perf_counter()
    try:
        await _ensure_index(paper_id)
        result = await get_pipeline().ask(paper_id, question)
    except Exception as e:
        await repo.fail_qa(qa_id, f"{type(e).__name__}: {e}")
        raise
    await repo.finish_qa(qa_id, result, int((time.perf_counter() - start) * 1000))
    return result


async def _background(paper_id: str, qa_id: int, question: str):
    try:
        await _answer_job(paper_id, qa_id, question)
    except Exception:
        pass            # already stored as failed; the UI reads it from the history


@router.post("/{paper_id}")
async def ask(paper_id: str, body: Question, background: BackgroundTasks, wait: bool = True):
    """`wait=true` (default) returns the answer. `wait=false` returns {id, status: pending} at once and the
    answer appears in GET /query/{paper_id}/history when ready."""
    repo = get_repo()
    if await repo.get_paper(paper_id) is None:
        raise HTTPException(404, "Paper not found")
    qa_id = await repo.start_qa(paper_id, body.question)
    if not wait:
        background.add_task(_background, paper_id, qa_id, body.question)
        return {"id": qa_id, "status": "pending"}
    try:
        return await _answer_job(paper_id, qa_id, body.question)
    except httpx.HTTPError as e:
        raise HTTPException(502, f"LLM backend error: {e}")


def _status(row) -> tuple[str, str | None]:
    """A pending job that is far too old was lost (e.g. the server restarted): report it as failed."""
    if row.status == "pending":
        age = (datetime.now(timezone.utc) - row.asked_at).total_seconds()
        if age > config.QA_STALE_SECONDS:
            return "failed", "Interrupted (the server may have restarted). Ask again."
    return row.status, row.error


@router.get("/{paper_id}/history")
async def history(paper_id: str, limit: int = 100):
    """Questions and answers, newest first."""
    repo = get_repo()
    if await repo.get_paper(paper_id) is None:
        raise HTTPException(404, "Paper not found")
    out = []
    for r in await repo.list_qa(paper_id, limit):
        status, error = _status(r)
        out.append({"id": r.id, "asked_at": r.asked_at, "question": r.question, "status": status, "error": error,
                    "answer": r.answer, "sources": r.sources, "sections_searched": r.sections_searched,
                    "latency_ms": r.latency_ms})
    return out
