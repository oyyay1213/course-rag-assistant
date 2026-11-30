"""BM25 关键词检索：中文 jieba 分词。"""
from __future__ import annotations

from rank_bm25 import BM25Okapi

from .ingestion import Chunk
from .text_utils import tokenize


class BM25Store:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        corpus = [tokenize(chunk.text) for chunk in chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        if not self._bm25 or not self.chunks:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results = []
        for idx in order[:top_k]:
            if scores[idx] > 0:
                results.append((self.chunks[idx], float(scores[idx])))
        return results
