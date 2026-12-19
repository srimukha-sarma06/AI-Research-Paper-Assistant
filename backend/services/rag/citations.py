"""Deterministic citation handling, so attribution does not depend on a small model following the format."""
import re

from backend.services.keywords.candidates import rarity

from . import config
from .index import tokenize
from .prompts import NOT_FOUND

CITE = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")
SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _strip_invalid(answer: str, n_sources: int) -> str:
    def keep(m):
        nums = [int(x) for x in re.split(r"\s*,\s*", m.group(1))]
        good = [n for n in nums if 1 <= n <= n_sources]
        return f" [{', '.join(map(str, good))}]" if good else ""
    return CITE.sub(keep, answer)


def attach_citations(answer: str, sources: list[dict]) -> str:
    """Drop citation numbers that point at nothing, then cite the best-supporting source for every
    uncited sentence whose content words are mostly found in that source."""
    if NOT_FOUND.lower() in answer.lower() or not sources:
        return answer
    answer = _strip_invalid(answer, len(sources))
    src_tokens = [set(tokenize(s["text"])) for s in sources]
    out = []
    for sent in SENTENCE.split(answer.strip()):
        if CITE.search(sent):
            out.append(sent)
            continue
        toks = set(tokenize(sent))
        if toks:
            weight = {t: rarity(t) for t in toks}          # distinctive words ("adam") count more than "model"
            total = sum(weight.values())
            scores = [sum(weight[t] for t in toks & st) / total for st in src_tokens]
            best = max(range(len(scores)), key=scores.__getitem__)
            if scores[best] >= config.CITE_MIN_OVERLAP:
                sent = re.sub(r"([.!?]?)\s*$", rf" [{best + 1}]\1", sent, count=1)
        out.append(sent)
    return " ".join(out)
