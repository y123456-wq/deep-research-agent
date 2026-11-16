import unittest
from pathlib import Path

from dra.corpus import Corpus, tokenize

BUNDLED_CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus"


class TestTokenize(unittest.TestCase):
    def test_mixes_ascii_words_and_cjk_bigrams(self):
        tokens = tokenize("RAG 检索增强 react")
        self.assertIn("rag", tokens)
        self.assertIn("react", tokens)
        self.assertIn("检索", tokens)
        self.assertIn("增强", tokens)
        self.assertIn("索增", tokens)  # 连续 CJK 字符逐位取二元组

    def test_single_cjk_char_kept(self):
        self.assertIn("好", tokenize("好"))


class TestCorpus(unittest.TestCase):
    def test_bundled_corpus_loads_all_docs(self):
        corpus = Corpus.from_directory(BUNDLED_CORPUS)
        self.assertEqual(len(corpus.docs), 6)
        titles = {d.title for d in corpus.docs}
        self.assertIn("RAG 检索增强生成", titles)

    def test_search_ranks_relevant_doc_first(self):
        corpus = Corpus.from_directory(BUNDLED_CORPUS)
        hits = corpus.search("RAG 检索增强生成的原理", top_k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0].doc_id, "rag")

    def test_search_respects_top_k(self):
        corpus = Corpus.from_directory(BUNDLED_CORPUS)
        hits = corpus.search("智能体 评估 工具", top_k=2)
        self.assertLessEqual(len(hits), 2)

    def test_search_empty_query_returns_empty(self):
        corpus = Corpus.from_directory(BUNDLED_CORPUS)
        self.assertEqual(corpus.search("   ", top_k=3), [])

    def test_empty_corpus_rejected(self):
        with self.assertRaises(ValueError):
            Corpus([])


if __name__ == "__main__":
    unittest.main()
