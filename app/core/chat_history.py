"""
In-memory chat history manager.
Stores conversation turns keyed by session_id.
"""

from typing import List, Dict, Optional
from datetime import datetime, timezone


_history: Dict[str, List[Dict]] = {}


def add_turn(session_id: str, query: str, answer: str, sources: List[Dict]) -> None:
    """Append a Q&A turn to the specified session's history."""
    if session_id not in _history:
        _history[session_id] = []
    _history[session_id].append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "answer": answer,
            "sources": sources,
        }
    )


def get_history(session_id: str) -> List[Dict]:
    """Return full history for a session (empty list if none)."""
    return _history.get(session_id, [])


def clear_history(session_id: str) -> None:
    """Delete all turns for a session."""
    _history.pop(session_id, None)


def list_sessions() -> List[str]:
    """Return all active session IDs."""
    return list(_history.keys())
