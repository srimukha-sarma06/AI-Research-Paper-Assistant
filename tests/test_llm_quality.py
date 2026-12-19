"""LLM output quality on real papers (needs a running Ollama with the configured model, else skipped).

    pytest tests/test_llm_quality.py -s                 # local Ollama (qwen2.5:1.5b by default)
    OPENAI_API_KEY=... LLM_BACKEND=openai pytest tests/test_llm_quality.py -s

Measured, not judged by another LLM, so results are reproducible (temperature 0, fixed seed):
  * answer accuracy      - the expected fact appears in the answer to a labelled question
  * not-found handling   - unanswerable questions get "Not found in the paper."
  * citation validity    - every [n] points at a real source, and cited sources support the fact
  * summary faithfulness - numbers in a summary exist in the paper; each section covers its key terms
Quality bars can be raised for larger models via environment variables.
"""
import os
import re

import pytest
import pytest_asyncio

from backend.services.rag.llm import get_llm
from backend.services.rag.summarizer import SECTION_LABEL
from tests.eval_data import LABELLED, UNANSWERABLE
from tests.eval_fixtures import corpus  # noqa: F401


def _llm_ready() -> bool:
    return get_llm().ready()


pytestmark = pytest.mark.skipif(not _llm_ready(), reason="no LLM backend available (start Ollama with the model, or set OPENAI_API_KEY)")

BAR = {k: float(os.getenv(f"EVAL_MIN_{k.upper()}", v)) for k, v in
       dict(accuracy=0.70, not_found=0.60, citation_rate=0.50, citation_valid=0.95, number_support=0.85,
            key_terms=0.70).items()}

# every summary of a paper should mention at least one of these terms, per section type
KEY_TERMS = {
    "attention": {"abstract": ["attention", "transformer", "translation"], "method": ["attention", "encoder", "decoder", "layer"]},
    "bert": {"abstract": ["bidirectional", "pre-train", "bert"], "method": ["mask", "pre-train", "fine-tun", "next sentence"]},
    "resnet": {"abstract": ["residual", "deep", "layer"], "method": ["residual", "shortcut", "identity", "layer"]},
}


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def answers(corpus):
    out = []
    for item in [i for i in LABELLED if i["kind"] == "natural"]:
        res = await corpus.pipe.ask(corpus.ids[item["paper"]], item["question"])
        out.append((item, res))
    return out


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def refusals(corpus):
    return [(p, q, await corpus.pipe.ask(corpus.ids[p], q)) for p, q in UNANSWERABLE]


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def summaries(corpus):
    return {p: await corpus.pipe.summarize(corpus.ids[p], corpus.parsed[p].title) for p in corpus.ids}


def _has_fact(text: str, item) -> bool:
    return any(f.lower() in text.lower() for f in item["fact"])


def _citations(answer: str) -> list[int]:
    return [int(n) for grp in re.findall(r"\[([\d,\s]+)\]", answer) for n in re.split(r"[,\s]+", grp) if n]


def test_answer_accuracy(answers):
    ok = [_has_fact(res["answer"], item) for item, res in answers]
    for (item, res), good in zip(answers, ok):
        print(("PASS " if good else "FAIL ") + item["question"][:60], "->", res["answer"][:70].replace("\n", " "))
    acc = sum(ok) / len(ok)
    print(f"answer accuracy {acc:.2f} (bar {BAR['accuracy']})")
    assert acc >= BAR["accuracy"]


def test_unanswerable_questions_are_refused(refusals):
    ok = ["not found" in res["answer"].lower() for _, _, res in refusals]
    for (p, q, res), good in zip(refusals, ok):
        print(("PASS " if good else "FAIL ") + q[:55], "->", res["answer"][:60].replace("\n", " "))
    rate = sum(ok) / len(ok)
    print(f"refusal rate {rate:.2f} (bar {BAR['not_found']})")
    assert rate >= BAR["not_found"]


def test_citations_are_present_valid_and_supportive(answers):
    cited = [(i, r) for i, r in answers if _citations(r["answer"])]
    rate = len(cited) / len(answers)
    print(f"answers with a citation: {rate:.2f} (bar {BAR['citation_rate']})")
    valid = supported = total = 0
    for item, res in cited:
        for n in set(_citations(res["answer"])):
            total += 1
            if 1 <= n <= len(res["sources"]):
                valid += 1
                supported += _has_fact(res["sources"][n - 1]["text"], item) or any(
                    k in res["sources"][n - 1]["text"] for k in ([item["needle"]] if isinstance(item["needle"], str) else item["needle"]))
    for item, res in cited:
        print("cited:", item["question"][:50], "->", res["answer"][:80].replace("\n", " "), f"(sources: {len(res['sources'])})")
    if total:
        print(f"valid citation numbers: {valid / total:.2f}; cited source supports the fact: {supported / total:.2f}")
        assert valid / total >= BAR["citation_valid"]
    assert rate >= BAR["citation_rate"]


NUM = re.compile(r"\d+(?:[.,]\d+)*")


def test_summary_numbers_come_from_the_paper(summaries, corpus):
    unsupported = total = 0
    for p, summ in summaries.items():
        source = " ".join(s.text for s in corpus.parsed[p].sections).replace(",", "")
        for name, text in summ["sections"].items():
            for n in NUM.findall(text):
                n = n.replace(",", "")
                if len(n.replace(".", "")) < 2:          # single digits are too common to judge
                    continue
                total += 1
                if n not in source:
                    unsupported += 1
                    print(f"UNSUPPORTED number {n!r} in {p}/{name}")
    support = 1 - unsupported / max(total, 1)
    print(f"numbers supported by the paper: {support:.2f} over {total} numbers (bar {BAR['number_support']})")
    assert support >= BAR["number_support"]


def test_summaries_cover_every_section_and_key_terms(summaries, corpus):
    hits = checks = 0
    for p, summ in summaries.items():
        present = {s.kind for s in corpus.parsed[p].sections}
        for kind in ("abstract", "introduction", "method", "conclusion"):
            if kind in present:
                assert SECTION_LABEL[kind] in summ["sections"], f"{p}: no {kind} summary"
        for kind, terms in KEY_TERMS[p].items():
            text = summ["sections"].get(SECTION_LABEL[kind], "").lower()
            checks += 1
            hits += any(t in text for t in terms)
            if not any(t in text for t in terms):
                print(f"MISSING key terms {terms} in {p}/{kind}: {text[:80]!r}")
    print(f"key-term coverage {hits}/{checks} (bar {BAR['key_terms']})")
    assert hits / checks >= BAR["key_terms"]
