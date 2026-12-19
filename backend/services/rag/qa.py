from . import config
from .citations import attach_citations
from .prompts import NOT_FOUND, QA_SYSTEM, qa_user
from .retriever import hybrid_search, route_sections


async def answer_question(index, embedder, llm, question: str, top_k: int = 6) -> dict:
    sections = route_sections(question, index.sections)
    hits = hybrid_search(index, embedder, question, top_k=top_k, sections=sections)
    if not hits:
        return {"answer": NOT_FOUND, "sources": [], "sections_searched": sections or "all"}
    excerpts = [(h.chunk.section_title, h.chunk.page, h.chunk.text) for h in hits]
    answer = await llm.chat(QA_SYSTEM, qa_user(question, excerpts), max_tokens=config.ANSWER_MAX_TOKENS)
    sources = [{"n": i, "section": h.chunk.section_title, "page": h.chunk.page, "score": round(h.score, 5),
                "text": h.chunk.text} for i, h in enumerate(hits, 1)]
    answer = attach_citations(answer, sources)
    return {"answer": answer, "sources": sources, "sections_searched": sections or "all"}
