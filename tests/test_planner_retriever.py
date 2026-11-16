import unittest

from dra.config import Config
from dra.llm import LLMClient
from dra.planner import plan
from dra.retriever import Retrieval, aggregate
from dra.corpus import Chunk

QUESTION = "RAG 和 ReAct 有什么区别，如何评估一个 Agent 的质量？"


class TestPlanner(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        self.llm = LLMClient(self.config)

    def test_offline_plan_splits_question_deterministically(self):
        first = plan(QUESTION, self.llm, self.config)
        second = plan(QUESTION, self.llm, self.config)
        self.assertFalse(first.used_llm)
        self.assertEqual(first.sub_questions, second.sub_questions)
        self.assertGreaterEqual(len(first.sub_questions), 2)
        self.assertLessEqual(len(first.sub_questions), self.config.max_subquestions)

    def test_offline_plan_single_part_appends_fallback(self):
        result = plan("多智能体编排", self.llm, self.config)
        self.assertEqual(len(result.sub_questions), 2)
        self.assertIn("关键概念", result.sub_questions[1])


class TestAggregate(unittest.TestCase):
    def test_multi_coverage_doc_ranks_first(self):
        chunk_a = Chunk("a", "A", "text", 1.0)
        chunk_b = Chunk("b", "B", "text", 0.9)
        retrievals = [
            Retrieval("子问题一", (chunk_a,)),
            Retrieval("子问题二", (chunk_a, chunk_b)),
        ]
        ranked = aggregate(retrievals)
        self.assertEqual(ranked[0].doc_id, "a")
        # 1.0 × (1 + 0.25 × 1) = 1.25
        self.assertAlmostEqual(ranked[0].score, 1.25, places=6)


if __name__ == "__main__":
    unittest.main()
