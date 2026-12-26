"""编排层：plan → retrieve → (synthesize ⇄ critique) → report。

重试策略：自检不通过时把问题清单作为 feedback 回传合成节点，
最多 max_iterations 轮；仍不通过则以 degraded 状态产出，不静默吞掉问题。
"""

from __future__ import annotations

from pathlib import Path

from . import critic, planner, report as report_mod, retriever, synthesizer
from .config import Config
from .corpus import Corpus
from .llm import LLMClient
from .trace import RunTrace


def run_research(
    question: str,
    config: Config,
    corpus: Corpus,
    llm: LLMClient | None = None,
    trace: RunTrace | None = None,
) -> report_mod.ResearchReport:
    llm = llm or LLMClient.from_config(config)
    trace = trace or RunTrace()

    with trace.span("plan") as span:
        plan_result = planner.plan(question, llm, config)
        if not plan_result.used_llm:
            span["status"] = "degraded"
            span["detail"] = "planner 离线降级"
        sub_questions = plan_result.sub_questions

    with trace.span("retrieve") as span:
        retrievals = retriever.retrieve(sub_questions, corpus, config)
        sources = retriever.aggregate(retrievals)
        if not sources:
            span["status"] = "degraded"
            span["detail"] = "语料无相关结果"

    status, iterations = "ok", 0
    synthesis = None
    for attempt in range(1, config.max_iterations + 1):
        iterations = attempt
        with trace.span(f"synthesize#{attempt}") as span:
            synthesis = synthesizer.synthesize(
                question,
                sub_questions,
                sources,
                llm,
                feedback=None if attempt == 1 else feedback,
                retrievals=retrievals,
            )
            if not synthesis.used_llm:
                span["status"] = "degraded"
                span["detail"] = "synthesizer 离线降级"
        with trace.span(f"critique#{attempt}"):
            result = critic.critique(
                synthesis.body, synthesis.citations, sources, retrievals
            )
        if result.ok:
            break
        feedback = "; ".join(result.issues)
        if attempt == config.max_iterations:
            status = "degraded"
            with trace.span("final-check") as span:
                span["status"] = "degraded"
                span["detail"] = f"自检 {attempt} 轮未通过: {feedback}"
            break
    else:  # pragma: no cover - for 循环必定被 break 或标记 degraded
        status = "degraded"

    with trace.span("report"):
        if synthesis is None:
            synthesis = synthesizer.Synthesis(body="合成失败：无可用结果。", citations=(), used_llm=False)
        report = report_mod.ResearchReport(
            run_id=trace.run_id,
            question=question,
            sub_questions=sub_questions,
            findings=synthesis.body,
            sources=sources,
            status=status,
            iterations=iterations,
            trace_summary=trace.summary(),
            citation_stats=critic.citation_stats(synthesis.citations, sources, retrievals),
        )
    return report
