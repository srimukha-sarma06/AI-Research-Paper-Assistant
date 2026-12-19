"""Deterministic candidate phrases: RAKE-style splitting + section-weighted, rarity-weighted frequency."""
import math
import re
from collections import Counter
from dataclasses import dataclass

from wordfreq import zipf_frequency

STOP = set("""a about above after again all also am an and any are as at be because been before being between both but by can
could did do does doing down during each few for from further had has have having he her here hers him his how i if in into
is it its itself just me more most my no nor not now of off on once only or other our ours out over own same she should so
some such than that the their theirs them then there these they this those through to too under until up us very was we
were what when where which while who whom why will with would you your via vs per etc e.g i.e et al
paper propose proposed proposes present presents presented show shows shown showed approach approaches method methods work
works result results however thus therefore using used use uses based novel new figure fig table section sections
introduction conclusion abstract experiments experiment may might given within without across among study studies
one two three first second third many several different various recent respectively furthermore moreover""".split())

SECTION_WEIGHT = {"title": 3, "abstract": 3, "introduction": 2, "conclusion": 2}
WORD = re.compile(r"[A-Za-z][A-Za-z0-9\-]*[A-Za-z0-9]|[A-Za-z]")
BOUNDARY = re.compile(r"[.,;:!?()\[\]{}\"“”/=<>|]|\s[-–—]\s")


@dataclass
class Candidate:
    phrase: str
    salience: float   # 0-1, relative to the best candidate


def rarity(word: str) -> float:
    """1 for words absent from the background list, ~0.2 for the most common words."""
    return max(0.2, min(1.0, (7.0 - zipf_frequency(word, "en")) / 7.0))


def _phrases(text: str, max_len: int = 3):
    for fragment in BOUNDARY.split(text):
        run: list[str] = []
        for w in WORD.findall(fragment) + [None]:
            if w is not None and w.lower() not in STOP and len(w) >= 3:
                run.append(w.lower())
                continue
            for n in range(1, max_len + 1):          # all n-grams inside a stopword-free run
                for i in range(len(run) - n + 1):
                    yield " ".join(run[i:i + n])
            run = []


def extract_candidates(title: str, sections: dict[str, str], top_n: int = 20) -> list[Candidate]:
    tf: Counter = Counter()
    for kind, text in [("title", title), *sections.items()]:
        w = SECTION_WEIGHT.get(kind, 1)
        for p in _phrases(text):
            tf[p] += w

    scored = {}
    for phrase, f in tf.items():
        words = phrase.split()
        if f < 2 and len(words) > 1:                  # one-off multiword n-grams are mostly noise
            continue
        r = sum(rarity(x) for x in words) / len(words)
        length_bonus = 1 + 0.25 * (len(words) - 1)
        scored[phrase] = (1 + math.log(f)) * r * length_bonus

    # a unigram that only exists inside a stronger n-gram adds nothing
    ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))
    kept: list[tuple[str, float]] = []
    for phrase, s in ranked:
        if any(phrase != k and f" {phrase} " in f" {k} " and s <= ks * 1.0 for k, ks in kept):
            continue
        kept.append((phrase, s))
        if len(kept) == top_n:
            break
    if not kept:
        return []
    top = kept[0][1]
    return [Candidate(p, s / top) for p, s in kept]
