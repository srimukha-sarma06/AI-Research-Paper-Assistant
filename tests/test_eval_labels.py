"""Guards the evaluation set itself: every gold needle must exist in its paper, every paper must parse sanely."""
import pytest

from tests.eval_data import LABELLED, PAPERS, TITLES
from tests.eval_fixtures import corpus  # noqa: F401  (fixture)


def test_every_needle_exists_in_exactly_the_right_paper(corpus):
    for item in LABELLED:
        gold = corpus.gold_chunks(item)
        assert gold, f"needle {item['needle']!r} not found in {item['paper']}"
        assert len(gold) <= 12, f"needle {item['needle']!r} is too generic ({len(gold)} gold chunks)"


@pytest.mark.parametrize("name", list(PAPERS))
def test_paper_parses_sanely(corpus, name):
    parsed = corpus.parsed[name]
    assert TITLES[name].lower() in parsed.title.lower() and "arxiv" not in parsed.title.lower()
    kinds = {s.kind for s in parsed.sections}
    assert {"abstract", "introduction"} <= kinds and "other" not in kinds
    assert not any(s.title.islower() for s in parsed.sections), "lowercase body line parsed as a heading"


@pytest.mark.parametrize("name", list(PAPERS))
def test_chunk_sizes_on_real_text(corpus, name):
    toks = [corpus.pipe.embedder.count_tokens(c.text) for c in corpus.chunks[name]]
    assert max(toks) <= 420                                   # 400 cap (+ small overlap slack)
    assert sum(t < 40 for t in toks) / len(toks) < 0.1        # few tiny fragments
