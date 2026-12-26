"""引用覆盖率统计的单元测试与端到端渲染校验。"""
import unittest
from pathlib import Path

from dra.config import Config
from dra.corpus import Chunk, Corpus
from dra.critic import citation_stats
from dra.graph import run_research
from dra.retriever import Retrieval

BUNDLED_CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus"


class TestCitationStats(unittest.TestCase):
    def setUp(self):
        self.sources = [
            Chunk("rag", "RAG", "RAG 在生成前先从知识库检索相关文档。" * 3, 1.0),
            Chunk("react", "ReAct", "ReAct 让模型交替进行推理与行动。" * 3, 0.9),
        ]
        self.retrievals = [
            Retrieval("RAG 是什么", (self.sources[0],)),
            Retrieval("ReAct 是什么", (self.sources[1],)),
        ]

    def test_full_coverage(self):
        stats = citation_stats((1, 2), self.sources, self.retrievals)
        self.assertEqual(stats["cited_sources"], 2)
        self.assertEqual(stats["covered_subquestions"], 2)
        self.assertEqual(stats["subquestion_coverage"], 1.0)

    def test_partial_coverage_and_invalid_citation_ignored(self):
        stats = citation_stats((1, 99), self.sources, self.retrievals)
        self.assertEqual(stats["cited_sources"], 1)
        self.assertEqual(stats["covered_subquestions"], 1)
        self.assertEqual(stats["subquestion_coverage"], 0.5)

    def test_empty_retrievals_no_division_error(self):
        stats = citation_stats((), [], [])
        self.assertEqual(stats["subquestion_coverage"], 0.0)
        self.assertEqual(stats["total_subquestions"], 0)

    def test_report_renders_coverage_metadata(self):
        report = run_research(
            "RAG 和 ReAct 有什么区别，如何评估一个 Agent 的质量？",
            Config(),
            Corpus.from_directory(BUNDLED_CORPUS),
        )
        markdown = report.render_markdown()
        self.assertIn("- citation_coverage:", markdown)
        self.assertIn("- cited_sources:", markdown)
        self.assertGreaterEqual(report.citation_stats["covered_subquestions"], 1)


if __name__ == "__main__":
    unittest.main()
