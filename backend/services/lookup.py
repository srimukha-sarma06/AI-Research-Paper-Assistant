from dataclasses import dataclass

from backend.deps import get_repo
from backend.services.keywords.sets import generate_queries
from backend.services.rag.pipeline import get_pipeline


@dataclass
class StoredQuery:
    terms: list[str]
    quality: float
    features: dict
    arxiv: str
    youtube: str


async def get_queries(paper_id: str, title: str) -> list[StoredQuery]:
    """FIS-selected queries for a paper: computed once, then read from the DB."""
    repo = get_repo()
    rows = await repo.get_queries(paper_id)
    if not rows:
        pipe = get_pipeline()
        sections = await repo.get_section_text(paper_id)
        await repo.save_queries(paper_id, await generate_queries(title, sections, pipe.embedder, pipe.llm))
        rows = await repo.get_queries(paper_id)
    return [StoredQuery(r.terms, r.quality, r.features, r.arxiv_query, r.youtube_query) for r in rows]


async def run_lookup(source: str, client, paper_id: str, top_k: int, refresh: bool) -> dict:
    """Run every query with a top-k search, aggregate, cache. Returns None if the paper is unknown."""
    repo = get_repo()
    paper = await repo.get_paper(paper_id)
    if paper is None:
        return None
    queries = await get_queries(paper_id, paper.title)
    if not queries:
        raise ValueError("Could not derive keywords from this paper")
    payload_q = [{"terms": q.terms, "quality": q.quality, "features": q.features,
                  "query": q.arxiv if source == "arxiv" else q.youtube} for q in queries]

    cached = None if refresh else await repo.get_lookup(paper_id, source)
    if cached is None:
        cached = await client.search_queries([{"query": q["query"], "score": q["quality"]} for q in payload_q], top_k=top_k)
        await repo.save_lookup(paper_id, source, cached)
    return {"paper_id": paper_id, "queries": payload_q, "results": cached}
