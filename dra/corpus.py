"""离线语料库 + 零依赖 TF-IDF 检索。

中文切分采用字符二元组（CJK bigram）方案：不引入 jieba 等依赖，
对短文档检索足够有效，且行为完全确定、可复现。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

_ASCII_TOKEN = re.compile(r"[A-Za-z0-9_+\-]+")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """英文按词、中文按字符二元组切分。"""
    tokens = [t.lower() for t in _ASCII_TOKEN.findall(text)]
    for run in _CJK_RUN.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    text: str
    tags: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    title: str
    text: str
    score: float


class Corpus:
    def __init__(self, docs: list[Doc]):
        if not docs:
            raise ValueError("语料库不能为空")
        self.docs = docs
        self._doc_tokens = {d.doc_id: tokenize(f"{d.title}\n{d.text}") for d in docs}
        self._doc_len = {k: len(v) for k, v in self._doc_tokens.items()}
        df: dict[str, int] = {}
        for tokens in self._doc_tokens.values():
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1
        n = len(docs)
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    @classmethod
    def from_directory(cls, path: str | Path) -> "Corpus":
        root = Path(path)
        files = sorted(root.glob("*.md"))
        if not files:
            raise ValueError(f"语料目录无 .md 文件: {root}")
        docs = []
        for file in files:
            lines = file.read_text(encoding="utf-8").splitlines()
            title = file.stem
            body_start = 0
            if lines and lines[0].startswith("# "):
                title = lines[0][2:].strip()
                body_start = 1
            text = "\n".join(lines[body_start:]).strip()
            docs.append(Doc(doc_id=file.stem, title=title, text=text))
        return cls(docs)

    def search(self, query: str, top_k: int = 3) -> list[Chunk]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        chunks: list[Chunk] = []
        for doc in self.docs:
            tokens = self._doc_tokens[doc.doc_id]
            if not tokens:
                continue
            tf: dict[str, int] = {}
            for token in tokens:
                tf[token] = tf.get(token, 0) + 1
            score = sum(
                self._idf.get(t, 0.0) * (tf.get(t, 0) / self._doc_len[doc.doc_id])
                for t in set(query_tokens)
            )
            if score > 0:
                chunks.append(Chunk(doc.doc_id, doc.title, doc.text, round(score, 6)))
        chunks.sort(key=lambda c: (-c.score, c.doc_id))
        return chunks[:top_k]
