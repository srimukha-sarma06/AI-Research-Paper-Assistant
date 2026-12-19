import pytest

from backend.services.keywords.candidates import extract_candidates
from backend.services.keywords.sets import generate_queries
from backend.services.rag.embeddings import Embedder
from backend.services.rag.parser import parse_pdf
from tests.sample_paper import build_pdf


@pytest.fixture(scope="module")
def paper():
    parsed = parse_pdf(build_pdf())
    return parsed.title, {s.kind: s.text for s in parsed.sections}


def test_candidates_are_specific_not_generic(paper):
    phrases = [c.phrase for c in extract_candidates(*paper)]
    assert any("graphloom" in p or "binding affinity" in p for p in phrases)
    assert not {"paper", "results", "method"} & set(phrases)


async def test_queries_are_multiple_distinct_and_deterministic(paper):
    emb = Embedder()
    a = await generate_queries(*paper, emb, llm=None)
    b = await generate_queries(*paper, emb, llm=None)
    assert 3 <= len(a) <= 5
    assert [q.terms for q in a] == [q.terms for q in b]
    assert len({q.arxiv for q in a}) == len(a)
    assert all(q.youtube.endswith("explained") for q in a)
    print([(q.terms, q.quality) for q in a])
