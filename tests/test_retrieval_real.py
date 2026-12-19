"""Retrieval quality on real papers: recall@k / MRR for dense-only vs BM25-only vs hybrid (+ section routing)."""
from collections import defaultdict

import pytest

from backend.services.rag import config
from backend.services.rag.retriever import hybrid_search, route_sections
from tests.eval_data import LABELLED
from tests.eval_fixtures import corpus  # noqa: F401

K = 5


def rank_of(ranked_ids, gold):
    return next((i for i, cid in enumerate(ranked_ids, 1) if cid in gold), None)


def strategies(corpus, item):
    idx, emb = corpus.index(item["paper"]), corpus.pipe.embedder
    q = item["question"]
    clean = q.replace('"', "")
    dense = [cid for cid, _ in idx.dense(emb.embed_query(clean), K, None)]
    sparse = [cid for cid, _ in idx.sparse(clean, K, None)]
    hybrid_all = [h.chunk.id for h in hybrid_search(idx, emb, q, top_k=K)]
    routed = [h.chunk.id for h in hybrid_search(idx, emb, q, top_k=K, sections=route_sections(q, idx.sections))]
    return {"dense": dense, "bm25": sparse, "hybrid": hybrid_all, "hybrid+routing": routed}


@pytest.fixture(scope="module")
def results(corpus):
    out = defaultdict(lambda: defaultdict(list))        # strategy -> kind -> [rank]
    for item in LABELLED:
        gold = corpus.gold_chunks(item)
        for name, ranked in strategies(corpus, item).items():
            out[name][item["kind"]].append(rank_of(ranked, gold))
            out[name]["all"].append(rank_of(ranked, gold))
    return out


def metrics(ranks):
    return sum(r is not None for r in ranks) / len(ranks), sum(1 / r for r in ranks if r) / len(ranks)


def test_report_and_floors(results):
    print(f"\n{'strategy':16}{'kind':9}{'recall@5':>9}{'MRR':>7}  (n)")
    for name in results:
        for kind in ("all", "natural", "exact"):
            rec, mrr = metrics(results[name][kind])
            print(f"{name:16}{kind:9}{rec:9.2f}{mrr:7.2f}  ({len(results[name][kind])})")
    rec, mrr = metrics(results["hybrid+routing"]["all"])
    assert rec >= 0.85 and mrr >= 0.6, f"hybrid+routing recall@5={rec:.2f} MRR={mrr:.2f}"


def test_hybrid_is_not_worse_than_either_retriever(results):
    h_rec, h_mrr = metrics(results["hybrid"]["all"])
    for other in ("dense", "bm25"):
        o_rec, o_mrr = metrics(results[other]["all"])
        assert h_rec >= o_rec - 0.05 and h_mrr >= o_mrr - 0.05, f"hybrid worse than {other}"


def test_exact_lookups_benefit_from_keyword_search(results):
    h_rec, _ = metrics(results["hybrid"]["exact"])
    d_rec, _ = metrics(results["dense"]["exact"])
    assert h_rec >= d_rec and h_rec >= 0.85


def test_quoted_phrase_is_ranked_first(corpus):
    for paper, phrase in (("resnet", "degradation problem"), ("bert", "WordPiece"), ("attention", "maximum path length")):
        idx, emb = corpus.index(paper), corpus.pipe.embedder
        top = hybrid_search(idx, emb, f'"{phrase}"', top_k=1)[0]
        assert phrase in top.chunk.text
