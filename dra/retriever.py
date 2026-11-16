"""检索与聚合：每个子问题独立检索，按覆盖度加权聚合去重。"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Config
from .corpus import Chunk, Corpus


@dataclass(frozen=True)
class Retrieval:
    sub_question: str
    chunks: tuple[Chunk, ...]


def retrieve(sub_questions: tuple[str, ...], corpus: Corpus, config: Config) -> list[Retrieval]:
    return [
        Retrieval(sub, tuple(corpus.search(sub, top_k=config.top_k)))
        for sub in sub_questions
    ]


def aggregate(retrievals: list[Retrieval]) -> list[Chunk]:
    """同一文档回答的子问题越多，排名越靠前。

    得分 = 最高相似度 × (1 + 0.25 × (覆盖子问题数 - 1))，完全确定、可解释。
    """
    best: dict[str, float] = {}
    coverage: dict[str, int] = {}
    meta: dict[str, Chunk] = {}
    for retrieval in retrievals:
        for chunk in retrieval.chunks:
            if chunk.doc_id not in best or chunk.score > best[chunk.doc_id]:
                best[chunk.doc_id] = chunk.score
                meta[chunk.doc_id] = chunk
            coverage[chunk.doc_id] = coverage.get(chunk.doc_id, 0) + 1
    ranked = sorted(
        (
            Chunk(
                doc_id=doc_id,
                title=chunk.title,
                text=chunk.text,
                score=round(best[doc_id] * (1 + 0.25 * (coverage[doc_id] - 1)), 6),
            )
            for doc_id, chunk in meta.items()
        ),
        key=lambda c: (-c.score, c.doc_id),
    )
    return ranked
