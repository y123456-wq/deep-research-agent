import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dra.config import Config
from dra.corpus import Corpus
from dra.graph import run_research
from dra.synthesizer import Synthesis
from dra.trace import RunTrace

BUNDLED_CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus"
QUESTION = "RAG 和 ReAct 有什么区别，如何评估一个 Agent 的质量？"


class TestGraphEndToEnd(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        self.corpus = Corpus.from_directory(BUNDLED_CORPUS)

    def test_offline_end_to_end_ok(self):
        report = run_research(QUESTION, self.config, self.corpus)
        self.assertEqual(report.status, "ok")
        self.assertEqual(report.iterations, 1)
        self.assertGreaterEqual(len(report.sources), 2)
        markdown = report.render_markdown()
        for section in ("## 研究问题", "## 子问题拆解", "## 研究发现", "## 参考来源"):
            self.assertIn(section, markdown)
        self.assertIn("[1]", report.findings)

    def test_deterministic_offline_run(self):
        first = run_research(QUESTION, self.config, self.corpus)
        second = run_research(QUESTION, self.config, self.corpus)
        self.assertEqual(first.findings, second.findings)

    def test_retry_loop_recovers_after_feedback(self):
        bad = Synthesis(body="结论没有任何引用。", citations=(), used_llm=False)
        good = Synthesis(
            body="### 1. 区别\n- RAG 检索增强生成。[1]\n- ReAct 推理行动交织。[2]",
            citations=(1, 2),
            used_llm=False,
        )
        with patch("dra.synthesizer.synthesize", side_effect=[bad, good]):
            report = run_research(QUESTION, self.config, self.corpus)
        self.assertEqual(report.status, "ok")
        self.assertEqual(report.iterations, 2)

    def test_max_iterations_marks_degraded(self):
        bad = Synthesis(body="始终没有引用的结论。", citations=(), used_llm=False)
        with patch("dra.synthesizer.synthesize", return_value=bad):
            report = run_research(QUESTION, self.config, self.corpus)
        self.assertEqual(report.status, "degraded")
        self.assertEqual(report.iterations, self.config.max_iterations)

    def test_trace_records_degraded_offline_spans(self):
        trace = RunTrace(run_dir=tempfile.mkdtemp())
        run_research(QUESTION, self.config, self.corpus, trace=trace)
        degraded = [s for s in trace.spans if s["status"] == "degraded"]
        self.assertTrue(degraded, "离线降级必须显式记录在 trace 中")
        self.assertEqual(trace.summary()["status"], "degraded")

    def test_report_written_to_disk(self):
        report = run_research(QUESTION, self.config, self.corpus)
        with tempfile.TemporaryDirectory() as tmp:
            path = report.write(Path(tmp) / "report.md")
            content = path.read_text(encoding="utf-8")
        self.assertIn("## 研究发现", content)
        self.assertIn(report.run_id, content)


if __name__ == "__main__":
    unittest.main()
