"""RAG 主流程：改写 → 混合检索 → 融合 → 重排 → 拒答判断 → 生成 → 来源组装。"""
from __future__ import annotations

from dataclasses import dataclass, field

from .bm25_store import BM25Store
from .fusion import FusedHit, rrf_fuse
from .generator import generate_answer
from .reranker import Reranker
from .rewrite import condense_question
from .settings import Settings
from .vector_store import VectorStore

REFUSAL_ANSWER = '根据现有课程资料无法回答该问题：未检索到足够相关的内容。请尝试更换问法，或补充相关课程文档。'


@dataclass
class AnswerResult:
    answer: str
    standalone_question: str
    refused: bool
    sources: list[dict] = field(default_factory=list)


class RAGPipeline:
    def __init__(self, settings: Settings, embedding_client, llm_client=None,
                 vector_store: VectorStore | None = None):
        self.settings = settings
        self.embeddings = embedding_client
        self.llm = llm_client
        if vector_store is None:
            vector_store = VectorStore.load(settings.index_path)
        self.vector_store = vector_store
        self.bm25_store = BM25Store(vector_store.chunks)
        self.reranker = Reranker(settings.rerank.enabled, settings.rerank.model, settings.rerank.top_n)

    @classmethod
    def from_index(cls, settings: Settings, embedding_client, llm_client=None) -> 'RAGPipeline':
        return cls(settings, embedding_client, llm_client)

    def _should_refuse(self, hits: list[FusedHit]) -> bool:
        if not hits:
            return True
        max_vector = max((h.vector_score or 0.0) for h in hits)
        max_bm25 = max((h.bm25_score or 0.0) for h in hits)
        return max_vector < self.settings.retrieval.min_similarity and max_bm25 <= 0.0

    def answer(self, question: str, history: list[dict] | None = None) -> AnswerResult:
        history = history or []
        standalone = question
        if history and self.settings.rewrite.enabled and self.llm is not None:
            standalone = condense_question(self.llm, history, question,
                                           self.settings.rewrite.max_history_turns)

        retrieval = self.settings.retrieval
        query_vector = self.embeddings.embed([standalone])[0]
        vector_hits = self.vector_store.search(query_vector, retrieval.vector_top_k)
        bm25_hits = self.bm25_store.search(standalone, retrieval.bm25_top_k)
        fused = rrf_fuse(vector_hits, bm25_hits, retrieval.rrf_k, retrieval.fusion_top_n)
        fused = self.reranker.rerank(standalone, fused)
        final_hits = fused[:retrieval.final_top_k]

        if self._should_refuse(final_hits):
            return AnswerResult(answer=REFUSAL_ANSWER, standalone_question=standalone, refused=True)

        if self.llm is None:
            raise ValueError('未配置 LLM 客户端，无法生成回答。')
        answer_text = generate_answer(self.llm, standalone, final_hits)
        sources = []
        for index, hit in enumerate(final_hits, start=1):
            chunk = hit.chunk
            sources.append({
                'index': index,
                'course': chunk.course,
                'chapter': chunk.chapter,
                'source': chunk.source,
                'snippet': chunk.text[:200],
                'vector_score': hit.vector_score,
                'bm25_score': hit.bm25_score,
                'rerank_score': hit.rerank_score,
            })
        return AnswerResult(answer=answer_text, standalone_question=standalone,
                            refused=False, sources=sources)
