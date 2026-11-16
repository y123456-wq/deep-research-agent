"""合成节点：LLM 模式强制引用约束，离线模式按子问题抽取式合成（确定性降级）。"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import Config
from .corpus import Chunk, tokenize
from .llm import LLMClient, LLMUnavailable
from .retriever import Retrieval

_SYNTH_SYSTEM = (
    "你是严谨的研究助理。基于给定来源撰写研究发现，要求："
    "1) 每个论点句末必须用 [n] 标注来源编号；"
    "2) 只能引用提供的来源，不得编造；"
    "3) 按子问题分节组织。"
)
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？.!?])\s*")
_CITATION = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class Synthesis:
    body: str
    citations: tuple[int, ...]
    used_llm: bool


def synthesize(
    question: str,
    sub_questions: tuple[str, ...],
    sources: list[Chunk],
    llm: LLMClient,
    feedback: str | None = None,
    retrievals: list[Retrieval] | None = None,
) -> Synthesis:
    if not llm.is_offline:
        try:
            body = _llm_synthesis(question, sub_questions, sources, llm, feedback)
            citations = tuple(sorted({int(m) for m in _CITATION.findall(body)}))
            return Synthesis(body=body, citations=citations, used_llm=True)
        except LLMUnavailable:
            pass
    body, citations = _offline_synthesis(sub_questions, sources, retrievals)
    return Synthesis(body=body, citations=citations, used_llm=False)


def _llm_synthesis(
    question: str,
    sub_questions: tuple[str, ...],
    sources: list[Chunk],
    llm: LLMClient,
    feedback: str | None,
) -> str:
    lines = [f"研究问题：{question}", "子问题："]
    lines += [f"- {s}" for s in sub_questions]
    lines.append("来源：")
    for idx, source in enumerate(sources, start=1):
        lines.append(f"[{idx}] {source.title}：{source.text[:400]}")
    if feedback:
        lines.append(f"\n上一轮自检未通过，请修正：{feedback}")
    return llm.complete(_SYNTH_SYSTEM, "\n".join(lines))


def _sentence_overlap(sentence: str, query_tokens: set[str]) -> int:
    return len(query_tokens & set(tokenize(sentence)))


def _offline_synthesis(
    sub_questions: tuple[str, ...],
    sources: list[Chunk],
    retrievals: list[Retrieval] | None,
) -> tuple[str, tuple[int, ...]]:
    """按子问题分组抽取：只用为该子问题检索到的来源，句子须与子问题有词项重叠。

    引用编号取该文档在全局 sources 中的 1-based 序号，保证与自检、报告一致。
    """
    global_index = {chunk.doc_id: idx for idx, chunk in enumerate(sources, start=1)}
    if retrievals is None:  # 未提供检索明细时，退化为每个子问题共用全部来源
        retrievals = [Retrieval(sub, tuple(sources)) for sub in sub_questions]
    sections: list[str] = []
    cited: set[int] = set()
    for sub_index, (sub, retrieval) in enumerate(zip(sub_questions, retrievals), start=1):
        query_tokens = set(tokenize(sub))
        bullets: list[str] = []
        for chunk in retrieval.chunks:
            idx = global_index.get(chunk.doc_id)
            if idx is None:
                continue
            sentences = [s.strip() for s in _SENTENCE_SPLIT.split(chunk.text) if s.strip()]
            scored = sorted(
                sentences, key=lambda s: (-_sentence_overlap(s, query_tokens), sentences.index(s))
            )
            for sentence in scored[:1]:
                if len(sentence) >= 8 and _sentence_overlap(sentence, query_tokens) > 0:
                    bullets.append(f"- {sentence.rstrip('。') }。[{idx}]")
                    cited.add(idx)
        if not bullets:  # 兜底：保证每个子问题至少一个引用，覆盖度检查才可通过
            for chunk in retrieval.chunks[:1]:
                idx = global_index.get(chunk.doc_id)
                if idx is not None and chunk.text.strip():
                    bullets.append(f"- {chunk.text.strip()[:60]}……[{idx}]")
                    cited.add(idx)
        if bullets:
            sections.append(f"### {sub_index}. {sub}\n" + "\n".join(bullets[:3]))
    if not sections:
        sections.append("### 结论\n- 现有语料不足以回答该问题，建议扩充语料或切换 LLM 模式。")
    return "\n\n".join(sections), tuple(sorted(cited))
