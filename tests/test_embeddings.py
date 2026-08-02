"""
Unit tests for app.core.embeddings

Tests cover:
- embed_text returns a vector of the correct dimension
- embed_text is L2-normalised (norm ≈ 1)
- Empty text returns a zero vector
- cosine_similarity of a vector with itself is 1.0
- cosine_similarity of orthogonal vectors is 0.0
- Similar texts score higher than dissimilar ones
"""

import math
import pytest
from app.core.embeddings import embed_text, cosine_similarity, tokenize
from app.config import EMBEDDING_DIM


# ── tokenize ─────────────────────────────────────────────────


def test_tokenize_basic():
    tokens = tokenize("Hello World 123")
    assert tokens == ["hello", "world", "123"]


def test_tokenize_strips_punctuation():
    tokens = tokenize("cats, dogs. fish!")
    assert tokens == ["cats", "dogs", "fish"]


def test_tokenize_empty():
    assert tokenize("") == []


# ── embed_text ────────────────────────────────────────────────


def test_embed_dimension():
    vec = embed_text("machine learning is powerful")
    assert len(vec) == EMBEDDING_DIM


def test_embed_is_normalized():
    vec = embed_text("retrieval augmented generation")
    norm = math.sqrt(sum(v * v for v in vec))
    assert abs(norm - 1.0) < 1e-6, f"Vector norm is {norm}, expected ~1.0"


def test_embed_empty_string_returns_zeros():
    vec = embed_text("   ")
    assert all(v == 0.0 for v in vec)


def test_embed_same_text_reproducible():
    text = "the quick brown fox"
    assert embed_text(text) == embed_text(text)


# ── cosine_similarity ─────────────────────────────────────────


def test_cosine_self_similarity():
    vec = embed_text("natural language processing")
    sim = cosine_similarity(vec, vec)
    assert abs(sim - 1.0) < 1e-6


def test_cosine_zero_vector():
    zero = [0.0] * EMBEDDING_DIM
    vec  = embed_text("some text")
    assert cosine_similarity(zero, vec) == 0.0
    assert cosine_similarity(vec, zero) == 0.0
    assert cosine_similarity(zero, zero) == 0.0


def test_cosine_similar_texts_higher_than_dissimilar():
    base      = embed_text("artificial intelligence machine learning")
    similar   = embed_text("deep learning neural networks AI")
    dissimilar = embed_text("cooking recipes pasta sauce garlic")

    sim_close = cosine_similarity(base, similar)
    sim_far   = cosine_similarity(base, dissimilar)
    assert sim_close > sim_far, (
        f"Similar pair ({sim_close:.4f}) should score higher than dissimilar ({sim_far:.4f})"
    )


def test_cosine_symmetry():
    a = embed_text("apple orange banana")
    b = embed_text("mango grape pineapple")
    assert abs(cosine_similarity(a, b) - cosine_similarity(b, a)) < 1e-9
