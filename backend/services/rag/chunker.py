"""Section-aware semantic chunking with a recursive-splitting fallback for oversized chunks."""
import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import config
from .parser import ParsedPaper

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


@dataclass
class Chunk:
    id: str
    paper_id: str
    section: str        # canonical kind
    section_title: str
    index: int
    page: int
    text: str


def split_sentences(text: str) -> list[str]:
    out = []
    for para in re.split(r"\n{2,}", text):
        out.extend(s.strip() for s in SENT_SPLIT.split(para) if s.strip())
    return out


def recursive_split(text, count, size=config.RECURSIVE_CHUNK_TOKENS,
                    overlap=config.RECURSIVE_OVERLAP_TOKENS,
                    seps=("\n\n", "\n", ". ", " ")) -> list[str]:
    """Split by the coarsest separator that works, then pack pieces up to `size` with `overlap`."""
    def pieces(t, level):
        if count(t) <= size or level >= len(seps):
            return [t]
        parts = [p for p in t.split(seps[level]) if p.strip()]
        if len(parts) == 1:
            return pieces(t, level + 1)
        parts = [p + (seps[level] if i < len(parts) - 1 else "") for i, p in enumerate(parts)]
        return [q for p in parts for q in pieces(p, level + 1)]

    chunks, cur = [], []
    for piece in pieces(text, 0):
        if cur and count("".join(cur) + piece) > size:
            chunks.append("".join(cur).strip())
            tail, total = [], 0           # carry trailing pieces as overlap
            for p in reversed(cur):
                total += count(p)
                if total > overlap:
                    break
                tail.insert(0, p)
            cur = tail
        cur.append(piece)
    if "".join(cur).strip():
        chunks.append("".join(cur).strip())
    return chunks


def semantic_groups(sentences: list[str], embed: Callable[[list[str]], np.ndarray]) -> list[list[str]]:
    if len(sentences) < 4:
        return [sentences]
    vecs = embed(sentences)
    dist = 1.0 - np.sum(vecs[:-1] * vecs[1:], axis=1)       # adjacent cosine distance (unit vectors)
    thr = np.percentile(dist, config.BREAKPOINT_PERCENTILE)
    groups, cur = [], [sentences[0]]
    for i, d in enumerate(dist):
        if d > thr:
            groups.append(cur)
            cur = []
        cur.append(sentences[i + 1])
    groups.append(cur)
    return groups


def chunk_section(text: str, embed, count) -> list[str]:
    groups = [" ".join(g) for g in semantic_groups(split_sentences(text), embed)]

    merged: list[str] = []                                   # fold tiny chunks into a neighbour
    for g in groups:
        if merged and (count(merged[-1]) < config.MIN_CHUNK_TOKENS or count(g) < config.MIN_CHUNK_TOKENS):
            merged[-1] += " " + g
        else:
            merged.append(g)

    out = []
    for g in merged:
        if count(g) > config.MAX_CHUNK_TOKENS:               # recursive fallback
            out.extend(recursive_split(g, count))
        else:
            out.append(g)
    return out


def chunk_paper(paper_id: str, parsed: ParsedPaper, embed, count) -> list[Chunk]:
    chunks, idx = [], 0
    for sec in parsed.sections:
        if sec.kind == "front" and len(sec.text) < 200:
            continue
        for text in chunk_section(sec.text, embed, count):
            chunks.append(Chunk(f"{paper_id}:{idx}", paper_id, sec.kind, sec.title, idx, sec.page, text))
            idx += 1
    return chunks
