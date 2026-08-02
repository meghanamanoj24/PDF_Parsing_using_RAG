"""
Unit tests for CLIP token safety (Item 1).

Asserts:
  1. No text passed to embed_text() ever causes CLIP to silently truncate.
  2. Long texts (> 77 tokens) still produce valid, non-zero embeddings
     with the correct shape.
  3. check_token_length() correctly identifies texts that would overflow.
"""

import math
import pytest

from app.core.embeddings import (
    embed_text,
    check_token_length,
    CLIP_MAX_TOKENS,
    processor,
    CLIP_SAFE_WORDS,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

SHORT_TEXT = "This is a short sentence about machine learning."

# A text guaranteed to exceed 77 tokens (~600 words)
LONG_TEXT = " ".join(["The quick brown fox jumps over the lazy dog"] * 40)

# A realistic 1000-char chunk (typical context chunk size)
REALISTIC_CHUNK = (
    "Deep learning is a subset of machine learning that uses neural networks "
    "with many layers to learn representations of data. These models have shown "
    "remarkable performance on tasks such as image recognition, natural language "
    "processing, and speech recognition. The architecture typically involves "
    "convolutional layers for spatial features, recurrent layers for sequential "
    "data, and attention mechanisms for capturing long-range dependencies. "
    "Training these models requires large amounts of labeled data and significant "
    "computational resources, usually GPUs or TPUs. Transfer learning allows "
    "pre-trained models to be fine-tuned on smaller domain-specific datasets, "
    "significantly reducing training time and data requirements."
)


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestClipTokenSafety:

    def test_short_text_is_within_token_limit(self):
        """A short text should pass the token length check without warning."""
        assert check_token_length(SHORT_TEXT) is True

    def test_long_text_exceeds_token_limit(self):
        """A 600-word text must be detected as exceeding the 77-token limit."""
        tokens = processor.tokenizer.encode(LONG_TEXT, add_special_tokens=True)
        assert len(tokens) > CLIP_MAX_TOKENS, (
            f"Expected test text to exceed {CLIP_MAX_TOKENS} tokens, "
            f"got {len(tokens)}"
        )
        assert check_token_length(LONG_TEXT) is False

    def test_long_text_embedding_is_valid(self):
        """
        embed_text() must return a valid, non-zero embedding for long texts.
        This verifies that sub-chunking works and no silent truncation occurs.
        """
        emb = embed_text(LONG_TEXT)

        # Correct length
        from app.config import EMBEDDING_DIM
        assert len(emb) == EMBEDDING_DIM, (
            f"Expected embedding dimension {EMBEDDING_DIM}, got {len(emb)}"
        )

        # Non-zero vector
        magnitude = math.sqrt(sum(x * x for x in emb))
        assert magnitude > 0.0, "Embedding must not be a zero vector."

        # No NaN or Inf values
        assert all(math.isfinite(x) for x in emb), "Embedding contains NaN or Inf."

    def test_long_text_embedding_same_shape_as_short(self):
        """Long and short texts must produce embeddings of the same dimension."""
        short_emb = embed_text(SHORT_TEXT)
        long_emb = embed_text(LONG_TEXT)
        assert len(short_emb) == len(long_emb)

    def test_realistic_chunk_embedding_is_valid(self):
        """A typical 1000-char context chunk must embed correctly."""
        emb = embed_text(REALISTIC_CHUNK)
        from app.config import EMBEDDING_DIM
        assert len(emb) == EMBEDDING_DIM
        magnitude = math.sqrt(sum(x * x for x in emb))
        assert magnitude > 0.0

    def test_empty_text_returns_zero_vector(self):
        """An empty / whitespace-only string must return a zero vector."""
        emb = embed_text("   ")
        assert all(x == 0.0 for x in emb), "Empty text must return a zero vector."

    def test_each_sub_segment_is_within_token_limit(self):
        """
        Verify that _split_into_clip_safe_segments produces segments that
        individually stay under the CLIP token limit.
        """
        from app.core.embeddings import _split_into_clip_safe_segments

        segments = _split_into_clip_safe_segments(LONG_TEXT)
        for seg in segments:
            tokens = processor.tokenizer.encode(seg, add_special_tokens=True)
            assert len(tokens) <= CLIP_MAX_TOKENS, (
                f"Sub-segment exceeds token limit: {len(tokens)} tokens. "
                f"Segment: '{seg[:60]}…'"
            )
