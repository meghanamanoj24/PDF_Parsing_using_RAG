"""
Multimodal RAG orchestration using LangChain and Google Gemini.

Items implemented here:
  6  — Sources panel: returns content_type + base64 thumbnail for image sources
  7  — Conversational memory: last N chat turns are prepended to the Gemini prompt
  9  — Retry/backoff: tenacity wraps the Gemini invoke() call
"""

import os
import logging
from typing import Dict, List, Optional

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.config import TOP_K, MAX_HISTORY_TURNS
from app.core.vector_store import search
from app.core import chat_history
from app.core.logger import get_logger, log_stage
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

logger = get_logger("rag_chat")

# With RRF (K=60), max score is ~0.032. We set threshold to 0.01 to ensure
# we only filter out truly irrelevant chunks (e.g. ones that didn't rank well in either).
CONFIDENCE_THRESHOLD = 0.01
MAX_IMAGE_SOURCES = 3   # max number of image thumbnails sent to Gemini


# ── LLM factory ──────────────────────────────────────────────────────────────

def _init_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        temperature=0.2,
        max_output_tokens=1500,
    )


# ── Gemini call with retry/backoff (Item 9) ───────────────────────────────────

@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=8),
    reraise=True,
)
def _invoke_llm(llm: ChatGoogleGenerativeAI, messages: list) -> str:
    """
    Call Gemini with automatic retry on transient failures.

    Newer versions of langchain-google-genai return response.content as a
    list of content blocks when the model processes multimodal inputs.
    We extract all text parts and join them into a single plain string.
    """
    response = llm.invoke(messages)
    content = response.content

    # Handle list-typed multimodal responses
    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif "text" in block:
                    text_parts.append(block["text"])
        return "\n".join(text_parts).strip()

    return str(content)


# ── History formatting (Item 7) ───────────────────────────────────────────────

def _format_history(session_id: str) -> str:
    """Return the last N turns as a conversation context string for the prompt."""
    if not session_id:
        return ""
    turns = chat_history.get_history(session_id)
    if not turns:
        return ""

    recent = turns[-MAX_HISTORY_TURNS:]
    lines = []
    for t in recent:
        lines.append(f"[User]: {t['query']}")
        lines.append(f"[Assistant]: {t['answer']}")
    return "\n".join(lines)


# ── Source formatting (Item 6) ────────────────────────────────────────────────

def _build_sources(retrieved: List[Dict]) -> List[Dict]:
    """
    Build the sources list returned to the UI.
    For image chunks: include content_type and base64 (thumbnail).
    For text chunks: include a short snippet.
    """
    sources = []
    for c in retrieved:
        ctype = c.get("content_type", "text")
        if ctype == "image":
            source = {
                "document_name": c["document_name"],
                "page_number": c["page_number"],
                "chunk_id": c["chunk_id"],
                "content_type": "image",
                "image_format": c.get("image_format", "PNG"),
                "snippet": c.get("caption") or f"[Image from Page {c['page_number']}]",
                "thumbnail": c["content"],   # full base64 for UI rendering
                "score": round(c["score"], 4),
            }
        elif ctype == "image_caption":
            source = {
                "document_name": c["document_name"],
                "page_number": c["page_number"],
                "chunk_id": c["chunk_id"],
                "content_type": "image_caption",
                "snippet": c["content"][:200],
                "score": round(c["score"], 4),
            }
        else:
            source = {
                "document_name": c["document_name"],
                "page_number": c["page_number"],
                "chunk_id": c["chunk_id"],
                "content_type": ctype,
                "snippet": c["content"][:200],
                "score": round(c["score"], 4),
            }
        sources.append(source)
    return sources


# ── Main entry point ──────────────────────────────────────────────────────────

def answer_query(
    query: str,
    document_filter: Optional[str] = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    session_id: Optional[str] = None,
) -> Dict:
    """
    Retrieve relevant chunks and generate a multimodal answer using Gemini.

    Args:
        query:                The user's question.
        document_filter:      Restrict retrieval to one document (optional).
        confidence_threshold: Minimum top-score to attempt generation.
        session_id:           Session ID for conversational memory (Item 7).

    Returns:
        { answer, sources, confidence, low_confidence }
    """
    with log_stage(logger, "answer_query"):

        # ── Retrieval ──────────────────────────────────────────────────────
        with log_stage(logger, "retrieval"):
            retrieved = search(query, top_k=TOP_K, document_filter=document_filter)

        if not retrieved:
            return {
                "answer": "No relevant content found in the indexed documents.",
                "sources": [],
                "confidence": 0.0,
                "low_confidence": True,
            }

        top_score = retrieved[0]["score"]
        low_confidence = top_score < confidence_threshold

        if low_confidence:
            answer = (
                "The query could not be answered with sufficient confidence from the "
                "indexed documents. The best match score was "
                f"{top_score:.4f}, which is below the threshold of {confidence_threshold}."
            )
        else:
            # ── Build Gemini prompt ────────────────────────────────────────
            text_chunks = [c for c in retrieved if c.get("content_type") not in ("image",)]
            image_chunks = [c for c in retrieved if c.get("content_type") == "image"]

            message_content = []

            # System instruction
            history_str = _format_history(session_id)  # Item 7
            system_text = (
                "You are a helpful document-intelligence assistant. "
                "Answer the user's question based ONLY on the provided context "
                "(text chunks and images). Cite page numbers where possible.\n"
            )
            if history_str:
                system_text += f"\nConversation history:\n{history_str}\n"

            message_content.append({"type": "text", "text": system_text})

            # Images (up to MAX_IMAGE_SOURCES)
            for img in image_chunks[:MAX_IMAGE_SOURCES]:
                fmt = (img.get("image_format") or "PNG").lower()
                if fmt == "jpeg":
                    fmt = "jpg"
                message_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/{fmt};base64,{img['content']}"},
                })
                # Provide caption context if available
                if img.get("caption"):
                    message_content.append({
                        "type": "text",
                        "text": f"(Image caption: {img['caption']})",
                    })

            # Text / caption / OCR chunks
            if text_chunks:
                combined_text = "\n\n".join([
                    f"--- {c['content_type'].upper()} | {c['document_name']} | Page {c['page_number']} ---\n{c['content']}"
                    for c in text_chunks
                ])
                message_content.append({
                    "type": "text",
                    "text": f"Retrieved context:\n{combined_text}",
                })

            # User query
            message_content.append({"type": "text", "text": f"User question: {query}"})

            # ── Generate answer ────────────────────────────────────────────
            with log_stage(logger, "gemini_generation"):
                try:
                    llm = _init_llm()
                    answer = _invoke_llm(llm, [HumanMessage(content=message_content)])
                except Exception as e:
                    logger.error(f"Gemini generation failed after retries: {e}")
                    answer = (
                        f"Error generating answer: {e}. "
                        "Please ensure GOOGLE_API_KEY is set correctly."
                    )

        sources = _build_sources(retrieved)

    return {
        "answer": answer,
        "sources": sources,
        "confidence": round(top_score, 4),
        "low_confidence": low_confidence,
    }