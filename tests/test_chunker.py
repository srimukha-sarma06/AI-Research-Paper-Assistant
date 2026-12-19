import numpy as np

from backend.services.rag import config
from backend.services.rag.chunker import chunk_section, recursive_split, split_sentences


def count(t):  # whitespace tokens are enough for unit tests
    return len(t.split())


def fake_embed(sents):
    # two topics: sentences mentioning "cat" vs "car"; orthogonal unit vectors
    return np.array([[1.0, 0.0] if "cat" in s else [0.0, 1.0] for s in sents])


def test_sentence_split():
    assert len(split_sentences("One is here. Two is there! Three?")) == 3


def test_semantic_boundary_between_topics():
    text = " ".join([f"The cat sat number {i}." for i in range(5)] + [f"The car drove number {i}." for i in range(5)])
    old = config.MIN_CHUNK_TOKENS
    config.MIN_CHUNK_TOKENS = 5
    try:
        chunks = chunk_section(text, fake_embed, count)
    finally:
        config.MIN_CHUNK_TOKENS = old
    assert len(chunks) == 2 and "cat" in chunks[0] and "car" in chunks[1]


def test_recursive_fallback_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(1000))
    parts = recursive_split(text, count, size=100, overlap=20)
    assert len(parts) > 1 and all(count(p) <= 100 for p in parts)
    assert set(parts[0].split()[-10:]) & set(parts[1].split()[:25])  # overlap present


def test_oversized_semantic_chunk_goes_recursive():
    text = " ".join(f"The cat sat number {i}." for i in range(300))   # one topic -> one huge group
    chunks = chunk_section(text, fake_embed, count)
    assert len(chunks) > 1 and all(count(c) <= config.MAX_CHUNK_TOKENS for c in chunks)
