import json
import unittest
from unittest.mock import patch

from raglab.answering import ExtractiveAnswerer, GeminiAnswerer
from raglab.core import Chunk


class ExtractiveAnswererTests(unittest.TestCase):
    def test_abstains_when_no_chunks_were_retrieved(self):
        result = ExtractiveAnswerer().answer("How do I set a query parameter?", [])

        self.assertTrue(result["abstained"])
        self.assertEqual(result["claims"], [])

    def test_claim_cites_the_retrieved_chunk_containing_its_text(self):
        source = "A query parameter becomes optional when it has a default value."
        chunks = [Chunk("query", 0, len(source), source)]

        result = ExtractiveAnswerer().answer("When is a query parameter optional?", chunks)

        self.assertFalse(result["abstained"])
        self.assertTrue(result["claims"])
        for claim in result["claims"]:
            with self.subTest(claim=claim):
                self.assertIn(claim["text"], source)
                self.assertEqual(claim["citations"], [1])


class GeminiAnswererTests(unittest.TestCase):
    def test_returns_validated_claims_with_their_citations(self):
        source = "The query parameter accepts a default value."
        chunks = [Chunk("query", 0, len(source), source)]
        claim = {"text": source, "citations": [1]}
        answerer = GeminiAnswerer("test-model", api_key="fixture")

        with patch("raglab.answering.HTTPSConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = model_response(claim)
            result = answerer.answer("Can I provide a default?", chunks)

        self.assertFalse(result["abstained"])
        self.assertEqual(result["claims"], [claim])
        self.assertIn("[1]", result["answer"])

    def test_rejects_a_model_citation_outside_the_retrieved_passages(self):
        source = "The query parameter accepts a default value."
        chunks = [Chunk("query", 0, len(source), source)]
        invalid_claim = {"text": source, "citations": [2]}
        answerer = GeminiAnswerer("test-model", api_key="fixture")

        with patch("raglab.answering.HTTPSConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = model_response(invalid_claim)
            with self.assertRaisesRegex(RuntimeError, "valid citations"):
                answerer.answer("Can I provide a default?", chunks)


def model_response(claim):
    return json.dumps({
        "candidates": [{
            "finishReason": "STOP",
            "content": {"parts": [{"text": json.dumps({"claims": [claim]})}]},
        }],
    }).encode("utf-8")
