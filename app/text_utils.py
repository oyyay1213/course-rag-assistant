"""中英文混合分词：jieba 搜索引擎模式 + 英文/数字规整。"""
from __future__ import annotations

import re

import jieba

_TOKEN_RE = re.compile(r'[\u4e00-\u9fa5a-z0-9]+')
_STOPWORDS = {'的', '了', '是', '在', '和', '与', '及', '或', '等', '中', '对', '为', '有', '哪些', '什么', '如何', '怎么'}


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = []
    for piece in jieba.lcut_for_search(text):
        piece = piece.strip()
        if not piece or piece in _STOPWORDS:
            continue
        if _TOKEN_RE.fullmatch(piece):
            tokens.append(piece)
    return tokens
