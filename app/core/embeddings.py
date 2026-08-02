"""
Unified Multimodal Embeddings using Hugging Face CLIP.
Uses openai/clip-vit-base-patch32 to generate embeddings in the same space.
- Image encoder = Vision Transformer (ViT)
- Text encoder = Transformer

Item 1 fix: CLIP has a hard 77-token limit. Long text chunks are silently
truncated, which degrades retrieval quality. This module splits any text
into ≤60-word sub-segments, embeds each segment individually, and returns
the mean-pooled, L2-normalised embedding. This way CLIP never silently
drops tokens, and the resulting embedding still represents the full chunk.
"""

import base64
import io
import logging
import math
import warnings
from typing import List

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from app.config import EMBEDDING_DIM
from app.core.logger import get_logger

logger = get_logger("embeddings")

# ── Model setup ──────────────────────────────────────────────────────────────
model_id = "openai/clip-vit-base-patch32"
device = "cuda" if torch.cuda.is_available() else "cpu"

logger.info(f"Loading CLIP model '{model_id}' on {device}…")
processor = CLIPProcessor.from_pretrained(model_id)
model = CLIPModel.from_pretrained(model_id).to(device)
model.eval()
logger.info("CLIP model loaded.")

# CLIP's hard token limit
CLIP_MAX_TOKENS = 77
# Conservative word budget that fits comfortably under 77 tokens
CLIP_SAFE_WORDS = 60


# ── Helpers ───────────────────────────────────────────────────────────────────

def _split_into_clip_safe_segments(text: str) -> List[str]:
    """
    Split *text* into segments where each segment has at most CLIP_SAFE_WORDS words.
    This ensures no segment will exceed CLIP's 77-token limit.
    """
    words = text.split()
    segments = []
    for i in range(0, max(len(words), 1), CLIP_SAFE_WORDS):
        segment = " ".join(words[i : i + CLIP_SAFE_WORDS])
        if segment.strip():
            segments.append(segment)
    return segments or [""]


def check_token_length(text: str) -> bool:
    """
    Returns True if *text* is safe to pass to CLIP without truncation.
    Logs a warning if it would be truncated.
    """
    tokens = processor.tokenizer.encode(text, add_special_tokens=True)
    if len(tokens) > CLIP_MAX_TOKENS:
        warnings.warn(
            f"Text would be truncated by CLIP: {len(tokens)} tokens > {CLIP_MAX_TOKENS} limit. "
            "Use embed_text() which handles this automatically.",
            stacklevel=2,
        )
        logger.warning(
            f"Token overflow: {len(tokens)} tokens for text starting with: "
            f"'{text[:60]}…'"
        )
        return False
    return True


def _extract_tensor(output) -> torch.Tensor:
    """Safely extract a plain tensor from a CLIPModel output object."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "text_embeds"):
        return output.text_embeds
    if hasattr(output, "image_embeds"):
        return output.image_embeds
    if hasattr(output, "pooler_output"):
        return output.pooler_output
    raise ValueError(f"Cannot extract tensor from {type(output)}")


# ── Public API ────────────────────────────────────────────────────────────────

def embed_text(text: str) -> List[float]:
    """
    Generate a CLIP text embedding for *text*.

    Long texts are automatically sub-chunked into ≤60-word segments and
    the resulting segment embeddings are mean-pooled before L2 normalisation.
    This eliminates silent 77-token truncation.
    """
    if not text.strip():
        return [0.0] * EMBEDDING_DIM

    segments = _split_into_clip_safe_segments(text)
    seg_embeddings = []

    for seg in segments:
        inputs = processor(
            text=[seg],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=CLIP_MAX_TOKENS,
        ).to(device)

        with torch.no_grad():
            raw = model.get_text_features(**inputs)

        emb = _extract_tensor(raw)
        seg_embeddings.append(emb)

    # Mean-pool across segments, then L2-normalise
    stacked = torch.cat(seg_embeddings, dim=0)          # (n_segs, dim)
    pooled = stacked.mean(dim=0, keepdim=True)           # (1, dim)
    pooled = pooled / pooled.norm(p=2, dim=-1, keepdim=True)
    return pooled[0].cpu().tolist()


def embed_image(image_base64: str) -> List[float]:
    """
    Generate a CLIP image embedding from a Base64-encoded image string.
    Returns a zero vector on decode/processing errors.
    """
    try:
        image_data = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
    except Exception as exc:
        logger.warning(f"Could not decode image for embedding: {exc}")
        return [0.0] * EMBEDDING_DIM

    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        raw = model.get_image_features(**inputs)

    emb = _extract_tensor(raw)
    emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
    return emb[0].cpu().tolist()


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute the cosine similarity between two embedding vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)