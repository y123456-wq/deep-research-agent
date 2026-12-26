"""报告组装：研究发现 + 编号来源 + 运行元数据，落盘 Markdown。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .corpus import Chunk


@dataclass
class ResearchReport:
    run_id: str
    question: str
    sub_questions: tuple[str, ...]
    findings: str
    sources: list[Chunk] = field(default_factory=list)
    status: str = "ok"
    iterations: int = 1
    trace_summary: dict = field(default_factory=dict)
    citation_stats: dict = field(default_factory=dict)

    def render_markdown(self) -> str:
        lines = [
            f"# 研究报告：{self.question}",
            "",
            "## 研究问题",
            self.question,
            "",
            "## 子问题拆解",
        ]
        lines += [f"{i}. {s}" for i, s in enumerate(self.sub_questions, start=1)]
        lines += ["", "## 研究发现", "", self.findings, "", "## 参考来源"]
        lines += [f"[{i}] {s.title}（{s.doc_id}）" for i, s in enumerate(self.sources, start=1)]
        lines += [
            "",
            "---",
            f"- run_id: {self.run_id}",
            f"- status: {self.status}",
            f"- iterations: {self.iterations}",
            f"- spans: {self.trace_summary.get('span_count', 0)}"
            f"（降级 {self.trace_summary.get('degraded_count', 0)} 次）",
        ]
        if self.citation_stats:
            st = self.citation_stats
            lines += [
                f"- citation_coverage: {st.get('covered_subquestions', 0)}/{st.get('total_subquestions', 0)}"
                f"（{st.get('subquestion_coverage', 0.0):.0%} 子问题有引用覆盖）",
                f"- cited_sources: {st.get('cited_sources', 0)}/{st.get('total_sources', 0)}",
            ]
        return "\n".join(lines) + "\n"

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.render_markdown(), encoding="utf-8")
        return target
