"""可选重排：BGE Reranker（FlagEmbedding），未安装或未启用时直接透传。"""
from __future__ import annotations

from .fusion import FusedHit


class Reranker:
    def __init__(self, enabled: bool = False, model: str = 'BAAI/bge-reranker-v2-m3', top_n: int = 4):
        self.enabled = enabled
        self.model_name = model
        self.top_n = top_n
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            try:
                from FlagEmbedding import FlagReranker
            except ImportError as exc:
                raise RuntimeError(
                    '未安装 FlagEmbedding，无法启用重排。请执行 pip install FlagEmbedding，'
                    '或在 config.yaml 中关闭 rerank.enabled。') from exc
            self._model = FlagReranker(self.model_name, use_fp16=True)
        return self._model

    def rerank(self, query: str, hits: list[FusedHit]) -> list[FusedHit]:
        if not self.enabled or not hits:
            return hits[:self.top_n]
        model = self._ensure_model()
        pairs = [[query, hit.chunk.text] for hit in hits]
        scores = model.compute_score(pairs, normalize=True)
        if isinstance(scores, float):
            scores = [scores]
        for hit, score in zip(hits, scores):
            hit.rerank_score = float(score)
        return sorted(hits, key=lambda h: h.rerank_score or 0.0, reverse=True)[:self.top_n]
