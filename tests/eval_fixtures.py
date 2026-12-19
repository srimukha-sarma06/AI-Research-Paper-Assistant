import pathlib
from dataclasses import dataclass, field

import pytest

from backend.services.rag.chunker import chunk_paper
from backend.services.rag.parser import parse_pdf
from backend.services.rag.pipeline import RAGPipeline
from tests.eval_data import PAPERS

ROOT = pathlib.Path(__file__).resolve().parent.parent


@dataclass
class Corpus:
    pipe: RAGPipeline
    parsed: dict = field(default_factory=dict)
    chunks: dict = field(default_factory=dict)
    ids: dict = field(default_factory=dict)

    def index(self, name):
        return self.pipe.indexes.get(self.ids[name])

    def gold_chunks(self, item) -> set[str]:
        needles = [item["needle"]] if isinstance(item["needle"], str) else item["needle"]
        return {c.id for c in self.chunks[item["paper"]] if any(n in c.text for n in needles)}


@pytest.fixture(scope="session")
def corpus():
    pipe = RAGPipeline(persist_dir=None)
    c = Corpus(pipe)
    for name, path in PAPERS.items():
        pid = f"eval-{name}"
        pdf = (ROOT / path).read_bytes()
        info = pipe.ingest(pid, pdf)
        c.ids[name], c.parsed[name], c.chunks[name] = pid, parse_pdf(pdf), info["chunks"]
    return c
