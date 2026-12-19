import numpy as np
import transformers

transformers.logging.set_verbosity_error()   # counting tokens of long sections triggers a harmless length warning

from . import config


class Embedder:
    """Local sentence-transformers wrapper. Model loads lazily on first use."""

    def __init__(self, model_name: str = config.EMBED_MODEL):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([config.QUERY_PREFIX + query])[0]

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer.encode(text, add_special_tokens=False))
