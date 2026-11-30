"""RRF（Reciprocal Rank Fusion）多路召回融合。"""
from __future__ import annotations

from dataclasses import dataclass

from .ingestion import Chunk


@dataclass
class FusedHit:
    chunk: Chunk
    rrf_score: float
    vector_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None


def rrf_fuse(vector_hits: list[tuple[Chunk, float]],
             bm25_hits: list[tuple[Chunk, float]],
             k: int = 60,
             top_n: int = 6) -> list[FusedHit]:
    table: dict[str, FusedHit] = {}
    for rank, (chunk, score) in enumerate(vector_hits, start=1):
        hit = table.setdefault(chunk.id, FusedHit(chunk=chunk, rrf_score=0.0))
        hit.rrf_score += 1.0 / (k + rank)
        hit.vector_score = score
    for rank, (chunk, score) in enumerate(bm25_hits, start=1):
        hit = table.setdefault(chunk.id, FusedHit(chunk=chunk, rrf_score=0.0))
        hit.rrf_score += 1.0 / (k + rank)
        hit.bm25_score = score
    fused = sorted(table.values(), key=lambda h: h.rrf_score, reverse=True)
    return fused[:top_n]
