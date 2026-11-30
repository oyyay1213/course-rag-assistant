"""索引构建：文档 → 分块 → 向量化 → FAISS 落盘。"""
from __future__ import annotations

from pathlib import Path

from .ingestion import load_chunks
from .settings import Settings
from .vector_store import VectorStore


def build_index(docs_dir: str | Path, settings: Settings, embedding_client) -> dict:
    chunks = load_chunks(docs_dir, settings.chunking.chunk_size, settings.chunking.chunk_overlap)
    if not chunks:
        raise ValueError(f'{docs_dir} 下没有可解析的文档（支持 .md/.txt/.pdf）')
    vectors = embedding_client.embed([chunk.text for chunk in chunks])
    store = VectorStore(chunks, vectors)
    store.save(settings.index_path)
    return {'chunk_count': len(chunks), 'index_dir': str(settings.index_path)}
