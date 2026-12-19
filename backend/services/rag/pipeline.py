from .chunker import Chunk, chunk_paper
from .embeddings import Embedder
from .index import IndexStore
from .llm import get_llm
from .parser import parse_pdf
from .qa import answer_question
from .summarizer import summarize_paper


class RAGPipeline:
    def __init__(self, embedder: Embedder | None = None, llm=None,
                 persist_dir: str | None = "data/chroma"):
        self.embedder = embedder or Embedder()
        self.llm = llm or get_llm()
        self.indexes = IndexStore(self.embedder, persist_dir)

    def ingest(self, paper_id: str, pdf_bytes: bytes) -> dict:
        """Parse, chunk and index a PDF. CPU-bound; call from a worker thread."""
        parsed = parse_pdf(pdf_bytes)
        chunks = chunk_paper(paper_id, parsed, self.embedder.embed, self.embedder.count_tokens)
        index = self.indexes.build(paper_id, chunks)
        text = "\n\n".join(s.text for s in parsed.sections)
        by_kind: dict[str, str] = {}
        for s in parsed.sections:
            by_kind[s.kind] = (by_kind.get(s.kind, "") + "\n\n" + s.text).strip()
        return {"title": parsed.title, "text": text, "section_text": by_kind, "parsed_sections": parsed.sections,
                "chunks": chunks, "n_chunks": len(chunks), "sections": index.sections}

    def ensure_index(self, paper_id: str, chunks: list[Chunk]):
        """Rebuild the in-memory/Chroma index from stored chunks (e.g. after a restart)."""
        return self.indexes.get(paper_id) or self.indexes.build(paper_id, chunks)

    async def summarize(self, paper_id: str, title: str) -> dict:
        return await summarize_paper(title, self._index(paper_id), self.embedder, self.llm)

    async def ask(self, paper_id: str, question: str) -> dict:
        return await answer_question(self._index(paper_id), self.embedder, self.llm, question)

    def _index(self, paper_id: str):
        index = self.indexes.get(paper_id)
        if index is None:
            raise KeyError(paper_id)
        return index


_pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline
