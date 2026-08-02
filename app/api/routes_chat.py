"""
Chat API routes.

Endpoints:
  POST /api/chat/          — standard RAG query (returns full response)
  GET  /api/chat/stream    — SSE streaming response (optional feature)
  GET  /api/chat/history   — retrieve conversation history for a session
  DELETE /api/chat/history — clear conversation history for a session
"""

import asyncio
import json
from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse
from app.models.schemas import ChatRequest, ChatResponse, HistoryResponse
from app.core.rag_chat import answer_query
from app.core import chat_history

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Standard RAG query endpoint.

    - Retrieves relevant chunks from the vector store
    - Produces an extractive answer with source citations
    - Stores the turn in session history
    - Optionally filters by document and confidence threshold
    """
    kwargs = {}
    if request.confidence_threshold is not None:
        kwargs["confidence_threshold"] = request.confidence_threshold

    result = answer_query(
        request.query,
        document_filter=request.document_filter,
        session_id=request.session_id,   # Item 7 — conversational memory
        **kwargs,
    )

    # Persist to chat history
    chat_history.add_turn(
        session_id=request.session_id,
        query=request.query,
        answer=result["answer"],
        sources=result["sources"],
    )

    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        confidence=result.get("confidence", 0.0),
        low_confidence=result.get("low_confidence", False),
        session_id=request.session_id,
    )


@router.get("/stream")
async def chat_stream(
    query: str = Query(..., description="The question to ask"),
    document_filter: str = Query(None, description="Optional document name to restrict search"),
    session_id: str = Query("default", description="Session ID for history tracking"),
):
    """
    Optional feature: Server-Sent Events (SSE) streaming response.

    Streams the answer word-by-word so the frontend can display it
    progressively without waiting for the full response.
    """
    result = answer_query(query, document_filter=document_filter)

    async def event_generator():
        # Stream answer tokens (words) one by one
        words = result["answer"].split(" ")
        for i, word in enumerate(words):
            token = word if i == 0 else " " + word
            payload = json.dumps({"type": "token", "content": token})
            yield f"data: {payload}\n\n"
            await asyncio.sleep(0.02)  # slight delay for streaming effect

        # Send sources as final event
        sources_payload = json.dumps({
            "type": "done",
            "sources": result["sources"],
            "confidence": result.get("confidence", 0.0),
            "low_confidence": result.get("low_confidence", False),
        })
        yield f"data: {sources_payload}\n\n"

        # Persist to history after stream completes
        chat_history.add_turn(
            session_id=session_id,
            query=query,
            answer=result["answer"],
            sources=result["sources"],
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/history", response_model=HistoryResponse)
async def get_history(session_id: str = Query("default", description="Session ID")):
    """Retrieve the full conversation history for a session."""
    turns = chat_history.get_history(session_id)
    return HistoryResponse(session_id=session_id, turns=turns)


@router.delete("/history")
async def clear_history(session_id: str = Query("default", description="Session ID")):
    """Clear all conversation history for a session."""
    chat_history.clear_history(session_id)
    return {"status": "cleared", "session_id": session_id}