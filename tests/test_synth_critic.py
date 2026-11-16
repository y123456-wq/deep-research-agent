import unittest
from unittest.mock import patch

from dra.config import Config
from dra.corpus import Chunk
from dra.critic import critique
from dra.llm import LLMClient
from dra.retriever import Retrieval
from dra.synthesizer import Synthesis, synthesize

QUESTION = "RAG 和 ReAct 有什么区别，如何评估一个 Agent 的质量？"
SUBS = ("RAG 和 ReAct 有什么区别", "如何评估一个 Agent 的质量")
SOURCES = [
    Chunk("rag", "RAG 检索增强生成", "RAG 在生成前先从外部知识库检索相关文档，把片段注入提示词。" * 3, 1.0),
    Chunk("react", "ReAct 范式", "ReAct 让模型交替进行推理与行动，思考后调用工具并观察结果。" * 3, 0.9),
]


class TestSynthesizer(unittest.TestCase):
    def setUp(self):
        self.llm = LLMClient(Config())

    def test_offline_synthesis_carries_citations(self):
        result = synthesize(QUESTION, SUBS, SOURCES, self.llm)
        self.assertFalse(result.used_llm)
        self.assertIn("[1]", result.body)
        self.assertIn("[2]", result.body)
        self.assertEqual(result.citations, (1, 2))

    def test_llm_unavailable_falls_back_to_offline(self):
        with patch.object(LLMClient, "complete", side_effect=AssertionError("不应被调用")):
            result = synthesize(QUESTION, SUBS, SOURCES, self.llm)
        self.assertFalse(result.used_llm)


class TestCritic(unittest.TestCase):
    def _retrievals(self):
        return [
            Retrieval(SUBS[0], (SOURCES[0],)),
            Retrieval(SUBS[1], (SOURCES[1],)),
        ]

    def test_valid_synthesis_passes(self):
        body = "### 1. RAG 和 ReAct 有什么区别\n- RAG 侧重检索增强。[1]\n- ReAct 侧重推理行动交织。[2]"
        result = critique(body, (1, 2), SOURCES, self._retrievals())
        self.assertTrue(result.ok, result.issues)

    def test_detects_invalid_citation_index(self):
        body = "### 1. 区别\n- RAG 检索增强生成。[1]\n- ReAct 推理行动。[2]"
        result = critique(body, (1, 5), SOURCES, self._retrievals())
        self.assertFalse(result.ok)
        self.assertIn("引用了不存在的来源编号: [5]", result.issues)

    def test_detects_uncovered_sub_question(self):
        body = "### 1. 区别\n- RAG 检索增强生成。[1]"
        result = critique(body, (1,), SOURCES, self._retrievals())
        self.assertFalse(result.ok)
        self.assertTrue(any("缺少引用覆盖" in issue for issue in result.issues))

    def test_detects_empty_and_uncited_body(self):
        self.assertFalse(critique("", (), SOURCES, self._retrievals()).ok)
        self.assertFalse(critique("没有引用的结论" * 5, (), SOURCES, self._retrievals()).ok)


if __name__ == "__main__":
    unittest.main()
