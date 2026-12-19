import os

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from backend.deps import get_repo
from backend.services.rag.pipeline import get_pipeline
from backend.services.rag.summarizer import SECTION_LABEL, SECTION_ORDER

router = APIRouter(prefix="/summary", tags=["summary"])
PDF_DIR = os.getenv("PDF_DIR", "data/pdfs")


async def _run_summary(paper_id: str, title: str):
    repo, pipe = get_repo(), get_pipeline()
    try:
        await repo.set_summary(paper_id, await pipe.summarize(paper_id, title), pipe.llm.model)
    except Exception as e:  # surfaced via GET /summary/{id}
        await repo.set_summary_failed(paper_id, str(e))


@router.post("/upload")
async def upload_paper(background: BackgroundTasks, file: UploadFile = File(...)):
    """Upload a PDF: it is parsed, indexed and stored now; the summary is generated right after."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    repo, data = get_repo(), await file.read()
    paper = await repo.create_paper(file.filename)
    try:
        info = await run_in_threadpool(get_pipeline().ingest, paper.id, data)
        await repo.save_ingest(paper.id, info["title"], info["parsed_sections"], info["chunks"])
    except Exception as e:
        await repo.set_summary_failed(paper.id, f"ingest failed: {e}")
        raise HTTPException(422, f"Could not process PDF: {e}")
    os.makedirs(PDF_DIR, exist_ok=True)
    with open(os.path.join(PDF_DIR, f"{paper.id}.pdf"), "wb") as f:
        f.write(data)
    background.add_task(_run_summary, paper.id, info["title"])
    return {"paper_id": paper.id, "filename": paper.filename, "title": info["title"],
            "n_chunks": info["n_chunks"], "sections": info["sections"], "summary_status": "pending"}


def _in_reading_order(sections: dict) -> dict:
    """JSONB does not keep key order, so restore the paper's section order here."""
    order = {SECTION_LABEL[k]: i for i, k in enumerate(SECTION_ORDER)}
    return dict(sorted(sections.items(), key=lambda kv: order.get(kv[0], len(order))))


@router.get("/{paper_id}")
async def get_summary(paper_id: str):
    repo = get_repo()
    paper = await repo.get_paper(paper_id)
    if paper is None:
        raise HTTPException(404, "Paper not found")
    summary = await repo.get_summary(paper_id)
    return {"paper_id": paper_id, "title": paper.title, "filename": paper.filename, "status": paper.summary_status, "error": paper.summary_error,
            "summary": {"title": paper.title, "sections": _in_reading_order(summary.sections), "text": summary.text} if summary else None}
