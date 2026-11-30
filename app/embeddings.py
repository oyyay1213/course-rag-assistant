"""Embedding 客户端：OpenAI 兼容接口 + 离线确定性哈希向量（测试/演示用）。"""
from __future__ import annotations

import hashlib
import math

from .text_utils import tokenize


class EmbeddingClient:
    """调用 OpenAI 兼容 embeddings 接口，支持批量。"""

    def __init__(self, model: str, api_key: str, base_url: str, batch_size: int = 16):
        from openai import OpenAI
        if not api_key:
            raise ValueError('缺少 OPENAI_API_KEY，无法调用 Embedding 接口；离线演示请使用 HashingEmbeddings。')
        self.model = model
        self.batch_size = batch_size
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            response = self._client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in response.data)
        return vectors


class HashingEmbeddings:
    """离线确定性向量：分词哈希投影，仅用于测试与无 API 环境的功能演示。

    不具备语义泛化能力，正式使用请配置真实 Embedding 接口。
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            for token in tokenize(text):
                digest = hashlib.md5(token.encode('utf-8')).digest()
                index = int.from_bytes(digest[:4], 'big') % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vec[index] += sign
            norm = math.sqrt(sum(value * value for value in vec))
            if norm > 0:
                vec = [value / norm for value in vec]
            vectors.append(vec)
        return vectors
