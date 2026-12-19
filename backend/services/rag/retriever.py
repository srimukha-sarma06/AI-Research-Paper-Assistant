"""Hybrid retrieval: dense + BM25 fused with weighted Reciprocal Rank Fusion."""
import re
from dataclasses import dataclass

from . import config
from .chunker import Chunk
from .index import PaperIndex

QUOTED = re.compile(r'"([^"]+)"')
EXACT_TOKEN = re.compile(r"\b(?:[A-Z]{2,}\w*|\w*[a-z][A-Z]\w*|\w+[_\-]\w+|\d+(?:\.\d+)?%?)\b")

SECTION_RULES = [
    ("abstract", r"\babstract\b|\bsummar"),
    ("introduction", r"\bcontribution|\bmotivat|\bgoal\b|\bobjective"),
    ("related_work", r"\brelated work|\bprior work|\bcompared? to existing|\bprevious (?:work|approach)"),
    ("method", r"\bmethod|\bapproach|\barchitecture|\balgorithm|\bpropos|\bmodel (?:work|design)|\bloss\b"),
    ("experiments", r"\bdataset|\bbaseline|\bmetric|\bexperiment|\bsetup|\bhyper-?param|\bimplementation"),
    ("results", r"\bresult|\baccuracy|\bperformance|\boutperform|\bscore|\bimprove|\bablation|\bbenchmark"),
    ("discussion", r"\blimitation|\bweakness|\bdiscussion"),
    ("conclusion", r"\blimitation|\bfuture work|\bconclu"),
]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_sim: float | None = None


def choose_weights(query: str) -> tuple[float, float]:
    """Quoted phrases and short lookups with numbers/acronyms favour keywords; long questions favour meaning."""
    n = len(query.split())
    if QUOTED.search(query) or (n <= 7 and EXACT_TOKEN.search(query)):
        return config.EXACT_WEIGHTS
    if n >= 8:
        return config.NATURAL_WEIGHTS
    return config.DEFAULT_WEIGHTS


def route_sections(query: str, available: list[str]) -> list[str] | None:
    """Rule-based query -> sections. None means search everything."""
    if QUOTED.search(query):          # an exact-phrase lookup says nothing about which section holds the answer
        return None
    q = query.lower()
    found = [s for s, pat in SECTION_RULES if re.search(pat, q) and s in available]
    return found[:2] or None


def _fuse(dense, sparse, weights, bonus: dict[str, float]) -> dict[str, float]:
    wd, ws = weights
    scores: dict[str, float] = {}
    for rank, (cid, _) in enumerate(dense, start=1):
        scores[cid] = scores.get(cid, 0) + wd / (config.RRF_K + rank)
    for rank, (cid, _) in enumerate(sparse, start=1):
        scores[cid] = scores.get(cid, 0) + ws / (config.RRF_K + rank)
    for cid, b in bonus.items():
        scores[cid] = scores.get(cid, 0) + b
    return scores


def hybrid_search(index: PaperIndex, embedder, query: str, top_k: int = 6,
                  sections: list[str] | None = None, fallback_to_all: bool = True) -> list[Hit]:
    if not index.chunks:
        return []
    weights = choose_weights(query)
    qvec = embedder.embed_query(query)
    phrases = [p.lower() for p in QUOTED.findall(query)]

    def run(secs):
        dense = index.dense(qvec, config.FETCH_K, secs)
        sparse = index.sparse(" ".join(QUOTED.sub(r"\1", query).split()), config.FETCH_K, secs)
        # verbatim quoted phrase earns the equivalent of a top-ranked BM25 hit
        bonus = {c.id: weights[1] / (config.RRF_K + 1)
                 for c in index.chunks
                 if phrases and (not secs or c.section in secs) and any(p in c.text.lower() for p in phrases)}
        return dense, _fuse(dense, sparse, weights, bonus)

    dense, scores = run(sections)
    best_sim = max((s for _, s in dense), default=0.0)
    if sections and fallback_to_all:
        # the router is a heuristic: widen to all sections when the filtered result is weak,
        # or when an unfiltered search finds a clearly better dense match outside the routed sections
        best_all = max((s for _, s in index.dense(qvec, 1, None)), default=0.0)
        if not scores or best_sim < config.WEAK_DENSE_SIM or best_all > best_sim + config.ROUTE_MARGIN:
            dense, scores = run(None)

    sims = dict(dense)
    top = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    return [Hit(index.by_id[cid], sc, sims.get(cid)) for cid, sc in top]
