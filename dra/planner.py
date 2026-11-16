"""查询拆解节点：LLM 模式按语义拆解，离线模式按标点确定性拆解。"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import Config
from .llm import LLMClient, LLMUnavailable

_SPLIT = re.compile(r"[。？?！!；;\n，,]")
_PLANNER_SYSTEM = (
    "你是研究规划助手。把用户的研究问题拆解为 2-4 个可独立检索的子问题，"
    "每行一个，只输出子问题本身，不要编号和解释。"
)


@dataclass(frozen=True)
class PlanResult:
    sub_questions: tuple[str, ...]
    used_llm: bool


def plan(question: str, llm: LLMClient, config: Config) -> PlanResult:
    if not llm.is_offline:
        try:
            raw = llm.complete(_PLANNER_SYSTEM, f"研究问题：{question}")
            subs = tuple(
                line.strip(" -·\t") for line in raw.splitlines() if len(line.strip(" -·\t")) >= 4
            )[: config.max_subquestions]
            if subs:
                return PlanResult(subs, used_llm=True)
        except LLMUnavailable:
            pass
    return PlanResult(_offline_plan(question, config.max_subquestions), used_llm=False)


def _offline_plan(question: str, max_subquestions: int) -> tuple[str, ...]:
    parts = [p.strip() for p in _SPLIT.split(question) if len(p.strip()) >= 4]
    if not parts:
        parts = [question.strip()]
    if len(parts) == 1:
        parts.append("上述问题涉及哪些关键概念与工程权衡")
    return tuple(parts[:max_subquestions])
