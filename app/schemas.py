"""接口数据模型。"""
from __future__ import annotations

from pydantic import BaseModel, Field


class HistoryTurn(BaseModel):
    role: str = Field(pattern='^(user|assistant)$')
    content: str


class AskRequest(BaseModel):
    question: str
    history: list[HistoryTurn] = Field(default_factory=list)


class SourceItem(BaseModel):
    index: int
    course: str
    chapter: str
    source: str
    snippet: str
    vector_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None


class AskResponse(BaseModel):
    answer: str
    standalone_question: str
    refused: bool
    sources: list[SourceItem] = Field(default_factory=list)


class UploadResponse(BaseModel):
    filename: str
    course: str
    chunk_count: int
    message: str


class HealthResponse(BaseModel):
    status: str
    index_ready: bool
    chunk_count: int
