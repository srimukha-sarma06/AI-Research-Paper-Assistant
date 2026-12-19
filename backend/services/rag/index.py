"""Per-paper hybrid index: Chroma (dense, with section metadata) + in-memory BM25."""
import re

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .chunker import Chunk

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being do does did
have has had this that these those it its we our they their what which who whom how why when where while than then
there here can could should would will may might also not no into over under between such so very more most
used use using each both any some per via about during after before""".split())


def _stem(w: str) -> str:
    """Minimal suffix stripping so 'achieves'/'achieve', 'trained'/'train', 'layers'/'layer' meet."""
    if w.isdigit() or len(w) <= 4:
        return w
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4 and not w.endswith("ss"):
            return w[: -len(suf)]
    return w


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class PaperIndex:
    def __init__(self, paper_id: str, chunks: list[Chunk], collection):
        self.paper_id = paper_id
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        self.collection = collection
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None
        self.sections = sorted({c.section for c in chunks})

    def dense(self, qvec: np.ndarray, k: int, sections: list[str] | None) -> list[tuple[str, float]]:
        where = {"section": {"$in": sections}} if sections else None
        res = self.collection.query(query_embeddings=[qvec.tolist()], n_results=min(k, len(self.chunks)), where=where)
        # collection uses cosine distance -> similarity = 1 - distance
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

    def sparse(self, query: str, k: int, sections: list[str] | None) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = []
        for c, s in zip(self.chunks, scores):
            if s > 0 and (not sections or c.section in sections):
                ranked.append((c.id, float(s)))
        return sorted(ranked, key=lambda x: -x[1])[:k]


class IndexStore:
    def __init__(self, embedder, persist_dir: str = config.CHROMA_DIR):
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=persist_dir) if persist_dir else chromadb.EphemeralClient()
        self._indexes: dict[str, PaperIndex] = {}

    def build(self, paper_id: str, chunks: list[Chunk]) -> PaperIndex:
        name = f"paper_{paper_id.replace('-', '')}"
        try:
            self.client.delete_collection(name)
        except Exception:
            pass
        col = self.client.create_collection(name, metadata={"hnsw:space": "cosine"})
        if chunks:
            # section title is prepended so headings contribute to the embedding
            vecs = self.embedder.embed([f"{c.section_title}: {c.text}" for c in chunks])
            col.add(
                ids=[c.id for c in chunks],
                embeddings=vecs.tolist(),
                documents=[c.text for c in chunks],
                metadatas=[{"section": c.section, "page": c.page, "index": c.index} for c in chunks],
            )
        idx = PaperIndex(paper_id, chunks, col)
        self._indexes[paper_id] = idx
        return idx

    def get(self, paper_id: str) -> PaperIndex | None:
        return self._indexes.get(paper_id)
