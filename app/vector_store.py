"""FAISS 向量库：内积检索（向量归一化后等价余弦相似度），支持落盘与加载。"""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from .ingestion import Chunk

INDEX_FILE = 'index.faiss'
DOCSTORE_FILE = 'docstore.json'


def _normalize(vectors: list[list[float]]) -> np.ndarray:
    array = np.asarray(vectors, dtype='float32')
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return array / norms


class VectorStore:
    def __init__(self, chunks: list[Chunk], vectors: list[list[float]]):
        if len(chunks) != len(vectors):
            raise ValueError('chunks 与 vectors 数量不一致')
        self.chunks = chunks
        self._matrix = _normalize(vectors) if vectors else np.zeros((0, 1), dtype='float32')
        self.index = faiss.IndexFlatIP(self._matrix.shape[1])
        if len(vectors):
            self.index.add(self._matrix)

    def search(self, query_vector: list[float], top_k: int) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        query = _normalize([query_vector])
        scores, ids = self.index.search(query, min(top_k, len(self.chunks)))
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx >= 0:
                results.append((self.chunks[int(idx)], float(score)))
        return results

    def save(self, index_dir: str | Path) -> None:
        directory = Path(index_dir)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / INDEX_FILE))
        payload = {'chunks': [chunk.to_dict() for chunk in self.chunks],
                   'vectors': self._matrix.tolist()}
        (directory / DOCSTORE_FILE).write_text(
            json.dumps(payload, ensure_ascii=False), encoding='utf-8')

    @classmethod
    def load(cls, index_dir: str | Path) -> 'VectorStore':
        directory = Path(index_dir)
        payload = json.loads((directory / DOCSTORE_FILE).read_text(encoding='utf-8'))
        chunks = [Chunk.from_dict(item) for item in payload['chunks']]
        return cls(chunks, payload['vectors'])

    @staticmethod
    def exists(index_dir: str | Path) -> bool:
        directory = Path(index_dir)
        return (directory / INDEX_FILE).exists() and (directory / DOCSTORE_FILE).exists()
