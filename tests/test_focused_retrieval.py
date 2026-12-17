import unittest
from unittest.mock import Mock

from raglab.core import Chunk
from raglab.focused_retrieval import FocusedRetriever


class FocusedRetrievalTests(unittest.TestCase):
    def test_simple_questions_use_the_original_ranker(self):
        underlying = Mock()
        for question in (
            "How do routes parse dates and times?",
            "What tool can parse local logs and do the encoding in one step?",
        ):
            with self.subTest(question=question):
                result = FocusedRetriever(underlying).rank(question, 3)
                underlying.rank.assert_called_once_with(question, 3)
                self.assertIs(result, underlying.rank.return_value)
                underlying.reset_mock()

    def test_independent_questions_each_have_space_to_contribute(self):
        first = Chunk("setup", 0, 2, "aa")
        second = Chunk("setup", 3, 5, "bb")
        third = Chunk("storage", 0, 2, "cc")
        questions = {
            "Where are the logs, and what sets the output level?": [first, second],
            "Where are the logs": [first, second],
            "what sets the output level?": [third],
        }
        underlying = Mock()
        underlying.rank.side_effect = lambda query, limit: questions[query][:limit]

        result = FocusedRetriever(underlying).rank(next(iter(questions)), 2)

        self.assertEqual(result, [first, third])

    def test_small_result_limit_preserves_top_full_question_result(self):
        underlying = Mock()
        question = "Where are the logs, and what sets the output level?"

        FocusedRetriever(underlying).rank(question, 1)

        underlying.rank.assert_called_once_with(question, 1)
