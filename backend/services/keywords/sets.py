"""Keyword-set generation: candidates -> candidate sets (LLM + clustering) -> FIS scoring -> greedy selection."""
import asyncio
import itertools
import json
import re
from dataclasses import dataclass, field

import numpy as np
from wordfreq import zipf_frequency

from backend.services.rag import config

from . import fis
from .candidates import Candidate, extract_candidates

N_SETS = 4
MIN_SETS, MAX_SETS = 3, 5
MIN_QUALITY = 0.35
SEEDS = 8
SET_SIZE = 3

GROUP_SYSTEM = (
    "You group research keyword phrases into search queries. Use ONLY phrases from the list. "
    'Reply with JSON only: {"sets": [["phrase", "phrase"], ...]} with exactly 4 different sets of 2-4 phrases each. '
    "Each set should describe one distinct topic of the paper."
)


@dataclass
class KeywordSet:
    terms: list[str]
    quality: float = 0.0
    features: dict = field(default_factory=dict)


@dataclass
class Query:
    terms: list[str]
    quality: float
    arxiv: str
    youtube: str
    features: dict = field(default_factory=dict)


def specificity(term: str) -> float:
    """0 for very common words, 1 for words absent from the background frequency list."""
    words = term.split()
    return float(np.mean([min(1.0, max(0.0, (6.0 - zipf_frequency(w, "en")) / 4.0)) for w in words]))


def _words(terms: list[str]) -> set[str]:
    return {w for t in terms for w in t.split()}


def cluster_sets(cands: list[Candidate], vecs: np.ndarray) -> list[list[str]]:
    """Deterministic fallback: each top phrase plus its nearest neighbours by embedding similarity."""
    sims = vecs @ vecs.T
    out = []
    for i in range(min(SEEDS, len(cands))):
        terms, used = [cands[i].phrase], set(cands[i].phrase.split())
        for j in np.argsort(-sims[i]):
            w = set(cands[j].phrase.split())
            if j != i and not (w & used):                  # no repeated words: "x" + "x reaches" is one idea
                terms.append(cands[j].phrase)
                used |= w
            if len(terms) == SET_SIZE:
                break
        out.append(terms)
    return out


_ARRAY = re.compile(r'\[\s*"[^"\[\]]*"(?:\s*,\s*"[^"\[\]]*")*\s*\]')


def _parse_sets(raw: str) -> list[list[str]]:
    """Parse the model's JSON. Small models often repeat a set until the token cap cuts the output mid-string,
    so when strict parsing fails, keep every complete list that was written before the cut."""
    try:
        return [s for s in json.loads(raw)["sets"] if isinstance(s, list)]
    except Exception:
        return [json.loads(m) for m in _ARRAY.findall(raw)]


async def llm_sets(llm, cands: list[Candidate]) -> list[list[str]]:
    """One LLM call grouping existing candidates. Any failure, timeout or unusable output yields no sets."""
    if llm is None:
        return []
    try:
        raw = await asyncio.wait_for(
            llm.chat(GROUP_SYSTEM, "Phrases: " + "; ".join(c.phrase for c in cands),
                     max_tokens=config.KEYWORD_MAX_TOKENS, json_mode=True),
            timeout=config.KEYWORD_LLM_TIMEOUT,        # cancelling closes the connection, which frees Ollama
        )
        valid = {c.phrase for c in cands}
        sets, seen = [], set()
        for s in _parse_sets(raw):
            terms = [t.lower().strip() for t in s if isinstance(t, str) and t.lower().strip() in valid]
            terms = list(dict.fromkeys(terms))
            terms = [t for t in terms if not any(t != o and set(t.split()) <= set(o.split()) for o in terms)]
            if len(terms) >= 2 and frozenset(terms) not in seen:
                seen.add(frozenset(terms))
                sets.append(terms[:4])
        return sets
    except Exception:
        return []


def _features(terms: list[str], sal: dict[str, float], vec: dict[str, np.ndarray], chosen: list[KeywordSet]) -> dict:
    salience = float(np.mean([sal[t] for t in terms]))
    spec = float(np.mean([specificity(t) for t in terms]))
    pairs = list(itertools.combinations(terms, 2))
    sim = float(np.mean([vec[a] @ vec[b] for a, b in pairs])) if pairs else 1.0
    coherence = min(1.0, max(0.0, (sim - 0.3) / 0.5))       # bge similarities of related phrases sit ~0.5-0.8
    w = _words(terms)
    overlap = max((len(w & _words(c.terms)) / len(w | _words(c.terms)) for c in chosen), default=0.0)
    return {"salience": salience, "specificity": spec, "coherence": coherence, "novelty": 1.0 - overlap}


def select_sets(pool: list[list[str]], cands: list[Candidate], embed) -> list[KeywordSet]:
    sal = {c.phrase: c.salience for c in cands}
    phrases = list(sal)
    mat = embed(phrases)
    vec = dict(zip(phrases, mat))

    unique, seen = [], set()
    for terms in pool:
        key = frozenset(terms)
        if key not in seen:
            seen.add(key)
            unique.append(terms)

    chosen: list[KeywordSet] = []
    remaining = list(unique)
    while remaining and len(chosen) < MAX_SETS:
        scored = []
        for terms in remaining:                              # novelty depends on what is already chosen
            f = _features(terms, sal, vec, chosen)
            scored.append((fis.score(**f), terms, f))
        q, terms, f = max(scored, key=lambda x: (x[0], -len(x[1])))
        if q < MIN_QUALITY and len(chosen) >= MIN_SETS:
            break
        chosen.append(KeywordSet(terms, q, f))
        remaining.remove(terms)
    return chosen


def to_queries(sets: list[KeywordSet], sal: dict[str, float]) -> list[Query]:
    queries = []
    for s in sets:
        top2 = sorted(s.terms, key=lambda t: -sal.get(t, 0))[:2]       # video titles are less technical
        queries.append(Query(s.terms, round(s.quality, 4), " ".join(s.terms), " ".join(top2) + " explained",
                             {k: round(v, 4) for k, v in s.features.items()}))
    return queries


async def generate_queries(title: str, sections: dict[str, str], embedder, llm=None) -> list[Query]:
    cands = extract_candidates(title, sections)
    if len(cands) < 2:
        return []
    vecs = embedder.embed([c.phrase for c in cands])
    pool = cluster_sets(cands, vecs) + await llm_sets(llm, cands)
    chosen = select_sets(pool, cands, embedder.embed)
    return to_queries(chosen, {c.phrase: c.salience for c in cands})
