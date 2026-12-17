import unittest

from raglab.core import Chunk
from raglab.lexical_answer import OfflineAnswerer


def answer(question, *passages, prefer_direct=False):
    chunks = [Chunk(str(rank), 0, len(passage), passage) for rank, passage in enumerate(passages)]
    return OfflineAnswerer(prefer_direct=prefer_direct).answer(question, chunks)


class OfflineAnswererTests(unittest.TestCase):
    def test_prefers_configuration_evidence_over_cooccurrence(self):
        result = answer(
            "What setting hides a diagnostic response?",
            "Diagnostic response settings are described below.",
            "To hide a diagnostic response, use `show_diagnostics=False`.",
        )
        self.assertEqual(result["claims"][0]["citations"], [2])

    def test_cites_each_requested_fact(self):
        result = answer(
            "Where do I declare the request timeout, and can a timeout be disabled?",
            "Declare the request timeout in the client configuration.",
            "To disable the timeout, set its value to `None`.",
        )
        self.assertEqual([claim["citations"] for claim in result["claims"]], [[1], [2]])

    def test_abstains_when_explicit_count_is_missing(self):
        result = answer(
            "How many background workers does the router create by default?",
            "The router sends each request to the default background worker pool.",
        )
        self.assertTrue(result["abstained"])

    def test_explanatory_quote_includes_the_adjacent_instruction(self):
        passage = "Set the configuration option to `retries=0`. This way you can skip automatic retries after failed requests."
        result = answer("How do I skip automatic retries after failed requests?", passage)
        self.assertEqual(result["claims"], [{"text": passage, "citations": [1]}])

    def test_numeric_constraint_can_match_a_code_excerpt_with_little_word_overlap(self):
        result = answer(
            "How would I make an integer path argument reject all values below 1?",
            "Integer path values are parsed before the arguments reach the handler.",
            "To enforce the lower bound on a path parameter, pass `ge=1` to `Path`.",
        )
        self.assertEqual(result["claims"][0]["citations"], [2])

    def test_inheritance_question_prefers_a_statement_of_the_relationship(self):
        result = answer(
            "What base class does CustomClient inherit from?",
            "To use the CustomClient class, add it to your project dependencies.",
            "CustomClient inherits directly from the `BaseConnection` class.",
            prefer_direct=True,
        )
        self.assertIn("BaseConnection", result["answer"])

    def test_argument_question_prefers_explanation_of_the_argument_value(self):
        result = answer(
            "What do I pass to the request client's payload argument?",
            "The request client validates the payload argument automatically.",
            "Pass a Python dictionary to the `payload` parameter.",
            prefer_direct=True,
        )
        self.assertIn("dictionary", result["answer"])
