"""Section-wise RAG summary: fixed queries per section -> retrieve -> LLM -> deterministic stitching."""
import asyncio

from . import config

from .prompts import SECTION_SUMMARY_SYSTEM, section_summary_user
from .retriever import hybrid_search

SECTION_ORDER = ["abstract", "introduction", "related_work", "method", "experiments", "results", "discussion", "conclusion"]
SECTION_LABEL = {
    "abstract": "Abstract", "introduction": "Introduction", "related_work": "Related Work",
    "method": "Method", "experiments": "Experimental Setup", "results": "Results",
    "discussion": "Discussion", "conclusion": "Conclusion",
}
FIXED_QUERIES = {
    "abstract": ["What is the paper about and what does it achieve?"],
    "introduction": ["What problem does the paper address and why does it matter?", "What are the main contributions?"],
    "related_work": ["How does this work differ from prior work?"],
    "method": ["What approach, architecture or algorithm is proposed?", "How is the model trained or applied?"],
    "experiments": ["Which datasets, baselines and metrics are used?", "What is the experimental setup?"],
    "results": ["What are the key quantitative findings?", "How does the method compare to baselines?"],
    "discussion": ["What are the limitations or caveats?"],
    "conclusion": ["What are the conclusions, limitations and future work?"],
    "body": ["What is the paper about?", "What method is proposed?", "What are the key results?"],
}
CHUNKS_PER_QUERY = 4
MAX_EXCERPTS = 6


async def summarize_section(index, embedder, llm, kind: str) -> str:
    queries = FIXED_QUERIES[kind]
    seen, excerpts = set(), []
    for q in queries:
        for hit in hybrid_search(index, embedder, q, top_k=CHUNKS_PER_QUERY, sections=[kind], fallback_to_all=False):
            if hit.chunk.id not in seen and len(excerpts) < MAX_EXCERPTS:
                seen.add(hit.chunk.id)
                excerpts.append(hit.chunk)
    excerpts.sort(key=lambda c: c.index)           # reading order
    return await llm.chat(
        SECTION_SUMMARY_SYSTEM,
        section_summary_user(SECTION_LABEL.get(kind, "Paper"), [c.text for c in excerpts], queries),
        max_tokens=config.SUMMARY_MAX_TOKENS,
    )


async def summarize_paper(title: str, index, embedder, llm) -> dict:
    kinds = [k for k in SECTION_ORDER if k in index.sections] or (["body"] if "body" in index.sections else [])
    summaries = await asyncio.gather(*(summarize_section(index, embedder, llm, k) for k in kinds))
    sections = {SECTION_LABEL.get(k, "Summary"): s for k, s in zip(kinds, summaries)}
    text = f"# {title}\n\n" + "\n\n".join(f"## {name}\n{s}" for name, s in sections.items())
    return {"title": title, "sections": sections, "text": text}
