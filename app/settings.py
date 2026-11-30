"""配置加载：YAML + 环境变量覆盖。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / 'config' / 'config.yaml'


@dataclass
class LLMConfig:
    base_url: str = 'https://api.siliconflow.cn/v1'
    model: str = 'Qwen/Qwen2.5-7B-Instruct'
    temperature: float = 0.2
    max_tokens: int = 1024
    api_key: str = ''


@dataclass
class EmbeddingConfig:
    model: str = 'BAAI/bge-m3'
    batch_size: int = 16


@dataclass
class ChunkingConfig:
    chunk_size: int = 512
    chunk_overlap: int = 80


@dataclass
class RetrievalConfig:
    vector_top_k: int = 8
    bm25_top_k: int = 8
    rrf_k: int = 60
    fusion_top_n: int = 6
    final_top_k: int = 4
    min_similarity: float = 0.30


@dataclass
class RerankConfig:
    enabled: bool = False
    model: str = 'BAAI/bge-reranker-v2-m3'
    top_n: int = 4


@dataclass
class RewriteConfig:
    enabled: bool = True
    max_history_turns: int = 3


@dataclass
class StorageConfig:
    index_dir: str = 'storage/index'
    knowledge_dir: str = 'data/knowledge'


@dataclass
class ServerConfig:
    host: str = '0.0.0.0'
    port: int = 8000


@dataclass
class Settings:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)
    rewrite: RewriteConfig = field(default_factory=RewriteConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    @property
    def index_path(self) -> Path:
        p = Path(self.storage.index_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def knowledge_path(self) -> Path:
        p = Path(self.storage.knowledge_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p


def _fill(dc, data: dict):
    for key, value in (data or {}).items():
        if hasattr(dc, key):
            setattr(dc, key, value)
    return dc


def load_settings(config_path: str | Path | None = None) -> Settings:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    raw = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    settings = Settings(
        llm=_fill(LLMConfig(), raw.get('llm', {})),
        embedding=_fill(EmbeddingConfig(), raw.get('embedding', {})),
        chunking=_fill(ChunkingConfig(), raw.get('chunking', {})),
        retrieval=_fill(RetrievalConfig(), raw.get('retrieval', {})),
        rerank=_fill(RerankConfig(), raw.get('rerank', {})),
        rewrite=_fill(RewriteConfig(), raw.get('rewrite', {})),
        storage=_fill(StorageConfig(), raw.get('storage', {})),
        server=_fill(ServerConfig(), raw.get('server', {})),
    )
    settings.llm.api_key = os.environ.get('OPENAI_API_KEY', settings.llm.api_key)
    settings.llm.base_url = os.environ.get('OPENAI_BASE_URL', settings.llm.base_url)
    settings.llm.model = os.environ.get('LLM_MODEL', settings.llm.model)
    settings.embedding.model = os.environ.get('EMBEDDING_MODEL', settings.embedding.model)
    return settings
