import unittest

from raglab.core import Chunk
from raglab.retrieval import BM25, Hybrid


class TitleAwareBM25Tests(unittest.TestCase):
    def test_title_terms_break_content_ties_without_changing_the_cited_passage(self):
        text = "Use this declaration to parse incoming values."
        unrelated = Chunk("path-params", 0, len(text), text)
        relevant = Chunk("query-params", 0, len(text), text)

        self.assertEqual(BM25([unrelated, relevant]).rank("query params", 1), [unrelated])
        ranked = BM25([unrelated, relevant], title_weight=3).rank("query params", 1)
        self.assertEqual(ranked, [relevant])

    def test_weighted_fusion_prefers_the_dense_only_result_when_both_rank_first(self):
        from unittest.mock import Mock

        lexical = Chunk("a", 0, 1, "a")
        semantic = Chunk("b", 0, 1, "b")
        keyword = Mock(**{"rank.return_value": [lexical]})
        dense = Mock(**{"rank.return_value": [semantic]})
        ranker = Hybrid(keyword, dense, dense_weight=1.5, minimum_depth=25)

        self.assertEqual(ranker.rank("topic", 1), [semantic])
        dense.rank.assert_called_once_with("topic", 25)
