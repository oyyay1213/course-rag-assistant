"""文档加载与分块：保留课程/章节元数据。

目录约定：knowledge_dir/<课程名>/<章节文件>.md|.txt|.pdf
课程名取自一级子目录；章节名优先取 Markdown 一级标题，否则取文件名。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

SUPPORTED_SUFFIXES = {'.md', '.txt', '.pdf'}
_SEPARATORS = ['\n\n', '\n', '。', '！', '？', '；', ' ', '']


@dataclass
class Chunk:
    id: str
    text: str
    course: str
    chapter: str
    source: str
    chunk_index: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'Chunk':
        return cls(**data)


def _read_text(path: Path) -> str:
    if path.suffix.lower() == '.pdf':
        reader = PdfReader(str(path))
        return '\n'.join(page.extract_text() or '' for page in reader.pages)
    return path.read_text(encoding='utf-8', errors='replace')


def _chapter_name(path: Path, text: str) -> str:
    if path.suffix.lower() == '.md':
        match = re.search(r'^#\s+(.+)$', text, flags=re.MULTILINE)
        if match:
            return match.group(1).strip()
    return path.stem


def load_chunks(docs_dir: str | Path, chunk_size: int = 512, chunk_overlap: int = 80) -> list[Chunk]:
    root = Path(docs_dir)
    if not root.exists():
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_SEPARATORS,
        keep_separator=False,
    )
    chunks: list[Chunk] = []
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        text = _read_text(path).strip()
        if not text:
            continue
        rel = path.relative_to(root)
        course = rel.parts[0] if len(rel.parts) > 1 else root.name
        chapter = _chapter_name(path, text)
        for index, piece in enumerate(splitter.split_text(text)):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(Chunk(
                id=f'{rel.as_posix()}::{index}',
                text=piece,
                course=course,
                chapter=chapter,
                source=rel.as_posix(),
                chunk_index=index,
            ))
    return chunks
