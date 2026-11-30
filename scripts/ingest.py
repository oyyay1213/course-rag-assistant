"""知识库构建命令行入口。

用法：
  python scripts/ingest.py --docs data/sample_docs            # 真实Embedding接口
  python scripts/ingest.py --docs data/sample_docs --offline  # 离线哈希向量（仅功能演示）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.embeddings import EmbeddingClient, HashingEmbeddings
from app.indexing import build_index
from app.settings import load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description='构建课程资料知识库索引')
    parser.add_argument('--docs', required=True, help='文档目录（<课程>/<章节文件>.md|.txt|.pdf）')
    parser.add_argument('--config', default=None, help='配置文件路径，默认 config/config.yaml')
    parser.add_argument('--offline', action='store_true', help='使用离线哈希向量（仅功能演示，无语义能力）')
    args = parser.parse_args()

    settings = load_settings(args.config)
    if args.offline:
        embeddings = HashingEmbeddings()
        print('提示：离线模式使用哈希向量，仅供流程演示，正式使用请配置 Embedding API。')
    else:
        embeddings = EmbeddingClient(settings.embedding.model, settings.llm.api_key,
                                     settings.llm.base_url, settings.embedding.batch_size)
    stats = build_index(args.docs, settings, embeddings)
    print(f"构建完成：{stats['chunk_count']} 个知识块 → {stats['index_dir']}")


if __name__ == '__main__':
    main()
