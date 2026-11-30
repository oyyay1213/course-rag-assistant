from app.ingestion import load_chunks


def test_courses_and_chapters(sample_chunks):
    courses = {chunk.course for chunk in sample_chunks}
    assert courses == {'计算机网络', '操作系统'}
    chapters = {chunk.chapter for chunk in sample_chunks}
    assert '第3章 内存管理' in chapters
    assert '第1章 计算机网络概述' in chapters
    assert '第2章 物理层' in chapters


def test_chunk_ids_unique_and_nonempty(sample_chunks):
    ids = [chunk.id for chunk in sample_chunks]
    assert len(ids) == len(set(ids))
    assert all(chunk.text.strip() for chunk in sample_chunks)


def test_chunk_size_respected(sample_docs_dir):
    chunks = load_chunks(sample_docs_dir, chunk_size=256, chunk_overlap=40)
    assert chunks
    # 分隔符切分允许少量边界余量
    assert all(len(chunk.text) <= 256 + 40 for chunk in chunks)


def test_empty_dir(tmp_path):
    assert load_chunks(tmp_path) == []
