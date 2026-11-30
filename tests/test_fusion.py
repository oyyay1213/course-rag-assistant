from app.fusion import rrf_fuse
from app.ingestion import Chunk


def make_chunk(cid: str) -> Chunk:
    return Chunk(id=cid, text=f'文本{cid}', course='课程', chapter='章节', source=f'{cid}.md', chunk_index=0)


def test_rrf_prefers_multi_source_hit():
    a, b, c, d = (make_chunk(x) for x in 'abcd')
    vector_hits = [(a, 0.9), (b, 0.8), (c, 0.7)]
    bm25_hits = [(b, 5.0), (d, 3.0)]
    fused = rrf_fuse(vector_hits, bm25_hits, k=60, top_n=4)
    assert fused[0].chunk.id == 'b'
    assert fused[0].vector_score == 0.8
    assert fused[0].bm25_score == 5.0


def test_rrf_top_n_and_scores():
    chunks = [make_chunk(str(i)) for i in range(10)]
    vector_hits = [(chunk, 1.0 - i * 0.1) for i, chunk in enumerate(chunks)]
    fused = rrf_fuse(vector_hits, [], k=60, top_n=3)
    assert len(fused) == 3
    assert fused[0].rrf_score > fused[1].rrf_score > fused[2].rrf_score
    assert all(hit.bm25_score is None for hit in fused)


def test_rrf_empty():
    assert rrf_fuse([], [], top_n=5) == []
