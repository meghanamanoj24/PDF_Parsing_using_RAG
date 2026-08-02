from pydantic import BaseModel
from typing import List, Optional


class UploadResponse(BaseModel):
    filename: str
    status: str
    pages: Optional[int] = None
    chunks_created: Optional[int] = None
    message: Optional[str] = None


class ChatRequest(BaseModel):
    query: str
    document_filter: Optional[str] = None
    session_id: str = "default"
    confidence_threshold: Optional[float] = None


class ChatSource(BaseModel):
    document_name: str
    page_number: int
    chunk_id: str
    snippet: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: List[ChatSource]
    confidence: float = 0.0
    low_confidence: bool = False
    session_id: str = "default"


class HistoryEntry(BaseModel):
    timestamp: str
    query: str
    answer: str
    sources: List[ChatSource]


class HistoryResponse(BaseModel):
    session_id: str
    turns: List[HistoryEntry]


class StreamRequest(BaseModel):
    query: str
    document_filter: Optional[str] = None
    session_id: str = "default"