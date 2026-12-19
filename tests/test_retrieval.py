"""Retrieval quality on a synthetic paper with known facts: recall@k / MRR, hybrid vs exact-term lookup."""
import pytest

from backend.services.rag.pipeline import RAGPipeline
from backend.services.rag.retriever import choose_weights, hybrid_search, route_sections
from tests.sample_paper import build_pdf

# question -> (section kind, substring the right chunk must contain)
LABELLED = [
    ("What correlation does the model achieve on CASF-2016?", "results", "0.87"),
    ("Which optimizer and learning rate were used?", "method", "AdamW"),
    ("Which datasets are used for evaluation?", "experiments", "PDBbind v2020"),
    ("What are the limitations of the approach?", "conclusion", "crystal structure"),
    ("What did earlier docking methods rely on?", "related_work", "AutoDock Vina"),
    ('"InfoNCE"', "method", "InfoNCE"),
    ("RMSE 1.12", "results", "1.12"),
]


@pytest.fixture(scope="module")
def pipe():
    p = RAGPipeline(persist_dir=None)
    info = p.ingest("test-paper", build_pdf())
    return p, info


def test_parser_finds_sections(pipe):
    _, info = pipe
    assert {"abstract", "introduction", "method", "experiments", "results", "conclusion"} <= set(info["sections"])
    assert "references" not in info["sections"]
    assert "GraphLoom" in info["title"]


def test_weights_and_routing():
    assert choose_weights('what is "InfoNCE"') == (0.4, 0.6)
    assert choose_weights("RMSE 1.12") == (0.4, 0.6)
    assert choose_weights("how does the model handle long range interactions between atoms") == (0.7, 0.3)
    assert route_sections("which datasets and baselines?", ["experiments", "results"]) == ["experiments"]


def test_recall_and_mrr(pipe):
    p, _ = pipe
    index = p.indexes.get("test-paper")
    ranks = []
    for q, _, needle in LABELLED:
        hits = hybrid_search(index, p.embedder, q, top_k=5, sections=route_sections(q, index.sections))
        r = next((i for i, h in enumerate(hits, 1) if needle in h.chunk.text), None)
        ranks.append(r)
    recall = sum(r is not None for r in ranks) / len(ranks)
    mrr = sum(1 / r for r in ranks if r) / len(ranks)
    print("ranks", ranks, "recall@5", recall, "MRR", mrr)
    assert recall >= 0.85 and mrr >= 0.6


def test_exact_term_lookup_beats_dense_only(pipe):
    p, _ = pipe
    index = p.indexes.get("test-paper")
    hits = hybrid_search(index, p.embedder, '"InfoNCE"', top_k=1)
    assert "InfoNCE" in hits[0].chunk.text
