import unittest

from raglab.core import Chunk
from raglab.extractive import EvidenceExtractiveAnswerer


class EvidenceExtractiveTests(unittest.TestCase):
    def answer(self, question, *passages):
        chunks = [Chunk(str(index), 0, len(text), text) for index, text in enumerate(passages)]
        result = EvidenceExtractiveAnswerer().answer(question, chunks)
        for claim in result["claims"]:
            self.assertIn(claim["text"], passages[claim["citations"][0] - 1])
        return result

    def test_prefers_a_passage_that_answers_over_an_echoed_question(self):
        result = self.answer(
            "How do I disable automatic retries?",
            "How do I disable automatic retries? Consult the user manual.",
            "To disable automatic retries, pass `retry=False` when opening the client.",
        )
        self.assertEqual(result["claims"][0]["citations"], [2])

    def test_quotes_each_independent_part_of_a_compound_question(self):
        result = self.answer(
            "Where is the worker config stored, and what flag enables verbose logging?",
            "Worker config is stored in the project directory.",
            "Use the `--verbose` flag to enable verbose logging.",
        )
        self.assertEqual([claim["citations"] for claim in result["claims"]], [[1], [2]])

    def test_abstains_if_context_only_mentions_a_different_quantity(self):
        result = self.answer(
            "What is the default retry delay in seconds?",
            "Set the retry delay in the client configuration. The request pool holds 30 connections.",
        )
        self.assertTrue(result["abstained"])

    def test_keeps_cited_quantity_with_the_requested_unit(self):
        result = self.answer(
            "What is the default retry delay in seconds?",
            "The default retry delay is 2 seconds.",
        )
        self.assertIn("2 seconds", result["answer"])

    def test_exact_parameter_name_must_be_in_the_quoted_fragment(self):
        result = self.answer(
            "What value should I use for worker_limit in the worker configuration?",
            "The worker configuration sets the idle worker timeout to 90 seconds.",
        )
        self.assertTrue(result["abstained"])

    def test_does_not_quote_an_incomplete_compound_answer(self):
        result = self.answer(
            "Where is the worker config stored, and what flag enables verbose logging?",
            "Worker config is stored in the project directory.",
        )
        self.assertTrue(result["abstained"])

