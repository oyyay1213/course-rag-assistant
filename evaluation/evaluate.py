"""检索效果评测：分块大小 × Top-K 网格对比，输出 Hit@K 与 MRR。

用法（完全离线，无需API）：
  python evaluation/evaluate.py --mode bm25
  python evaluation/evaluate.py --mode hybrid --embeddings hashing
配置真实Embedding接口后：
  python evaluation/evaluate.py --mode hybrid --embeddings api
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.bm25_store import BM25Store
from app.embeddings import EmbeddingClient, HashingEmbeddings
from app.fusion import rrf_fuse
from app.ingestion import load_chunks
from app.settings import load_settings
from app.vector_store import VectorStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def is_hit(chunk, item) -> bool:
    return chunk.course == item['expected_course'] and chunk.chapter == item['expected_chapter']


def evaluate(mode: str, embeddings_kind: str, chunk_sizes: list[int], top_ks: list[int]) -> list[dict]:
    settings = load_settings()
    qa = json.loads((PROJECT_ROOT / 'evaluation' / 'qa_sample.json').read_text(encoding='utf-8'))
    docs = PROJECT_ROOT / 'data' / 'sample_docs'
    if embeddings_kind == 'api':
        embeddings = EmbeddingClient(settings.embedding.model, settings.llm.api_key,
                                     settings.llm.base_url, settings.embedding.batch_size)
    else:
        embeddings = HashingEmbeddings()

    results = []
    for chunk_size in chunk_sizes:
        chunks = load_chunks(docs, chunk_size, settings.chunking.chunk_overlap)
        bm25 = BM25Store(chunks)
        vector = None
        if mode == 'hybrid':
            vectors = embeddings.embed([chunk.text for chunk in chunks])
            vector = VectorStore(chunks, vectors)
        for top_k in top_ks:
            hits_count = 0
            reciprocal_sum = 0.0
            for item in qa:
                if mode == 'bm25':
                    retrieved = [chunk for chunk, _ in bm25.search(item['question'], top_k)]
                else:
                    query_vector = embeddings.embed([item['question']])[0]
                    fused = rrf_fuse(vector.search(query_vector, top_k * 2),
                                     bm25.search(item['question'], top_k * 2),
                                     settings.retrieval.rrf_k, top_k)
                    retrieved = [hit.chunk for hit in fused]
                rank = next((i for i, chunk in enumerate(retrieved, 1) if is_hit(chunk, item)), None)
                if rank:
                    hits_count += 1
                    reciprocal_sum += 1.0 / rank
            results.append({
                'mode': mode, 'embeddings': embeddings_kind, 'chunk_size': chunk_size,
                'top_k': top_k, 'hit_rate': round(hits_count / len(qa), 4),
                'mrr': round(reciprocal_sum / len(qa), 4),
            })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description='CourseRAG 检索评测')
    parser.add_argument('--mode', choices=['bm25', 'hybrid'], default='bm25')
    parser.add_argument('--embeddings', choices=['hashing', 'api'], default='hashing')
    parser.add_argument('--chunk-sizes', default='256,512')
    parser.add_argument('--top-ks', default='3,5')
    args = parser.parse_args()

    chunk_sizes = [int(x) for x in args.chunk_sizes.split(',')]
    top_ks = [int(x) for x in args.top_ks.split(',')]
    results = evaluate(args.mode, args.embeddings, chunk_sizes, top_ks)

    print(f"{'mode':<8}{'embeddings':<12}{'chunk_size':<12}{'top_k':<8}{'Hit@K':<10}{'MRR':<10}")
    for row in results:
        print(f"{row['mode']:<8}{row['embeddings']:<12}{row['chunk_size']:<12}"
              f"{row['top_k']:<8}{row['hit_rate']:<10}{row['mrr']:<10}")
    output = PROJECT_ROOT / 'evaluation' / 'results.json'
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'结果已保存：{output}')


if __name__ == '__main__':
    main()
