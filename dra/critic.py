"""质量自检节点：引用合法性 + 子问题覆盖度检查，不通过则携带反馈重试。"""

from __future__ import annotations

from dataclasses import dataclass

from .corpus import Chunk
from .retriever import Retrieval


@dataclass(frozen=True)
class Critique:
    ok: bool
    issues: tuple[str, ...]


def critique(
    body: str,
    citations: tuple[int, ...],
    sources: list[Chunk],
    retrievals: list[Retrieval],
    min_body_chars: int = 20,
) -> Critique:
    """检查合成结果是否可溯源、是否覆盖了每个子问题。

    citations 为 1-based 的全局来源编号；sources 为聚合去重后的全局来源列表。
    """
    issues: list[str] = []
    if not body.strip():
        issues.append("内容为空")
    elif len(body.strip()) < min_body_chars:
        issues.append(f"内容过短（{len(body.strip())} < {min_body_chars} 字符）")
    invalid = sorted({c for c in citations if c < 1 or c > len(sources)})
    if invalid:
        issues.append(f"引用了不存在的来源编号: {invalid}")
    if not citations:
        issues.append("未标注任何引用，结论不可溯源")
    cited_doc_ids = {sources[c - 1].doc_id for c in citations if 1 <= c <= len(sources)}
    for retrieval in retrievals:
        if not any(chunk.doc_id in cited_doc_ids for chunk in retrieval.chunks):
            issues.append(f"子问题缺少引用覆盖: {retrieval.sub_question[:30]}")
    return Critique(ok=not issues, issues=tuple(issues))
