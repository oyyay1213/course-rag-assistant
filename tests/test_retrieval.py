from app.bm25_store import BM25Store
from app.embeddings import HashingEmbeddings
from app.vector_store import VectorStore


def test_bm25_finds_os_chapter(sample_chunks):
    store = BM25Store(sample_chunks)
    hits = store.search('页面置换算法有哪些', top_k=3)
    assert hits
    assert hits[0][0].course == '操作系统'


def test_vector_search_and_persistence(sample_chunks, tmp_path):
    embeddings = HashingEmbeddings()
    vectors = embeddings.embed([chunk.text for chunk in sample_chunks])
    store = VectorStore(sample_chunks, vectors)
    query = embeddings.embed(['香农公式 信噪比'])[0]
    hits = store.search(query, top_k=3)
    assert hits
    assert hits[0][0].chapter == '第2章 物理层'

    store.save(tmp_path)
    assert VectorStore.exists(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert len(loaded.chunks) == len(sample_chunks)
    hits2 = loaded.search(query, top_k=3)
    assert hits2[0][0].id == hits[0][0].id


def test_empty_stores():
    assert BM25Store([]).search('任意问题', 3) == []
    empty = VectorStore([], [])
    assert empty.search([0.0] * 8, 3) == []
