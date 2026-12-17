import unittest

from raglab.core import Chunk, Document
from raglab.offline_guide import OfflineGuide


class EmptyRetriever:
    def rank(self, query, k):
        return []


class OfflineGuideTests(unittest.TestCase):
    def setUp(self):
        self.text = "Set the retry delay to two seconds before reopening a request."
        self.source = Document("client", self.text, "https://example.com/client")
        self.rows = [{
            "question": "How long should a retry wait before reopening a request?",
            "aliases": ["What retry delay is configured for reopening a request?"],
            "answer": "Set the retry delay to two seconds.",
            "evidence": [{"doc_id": "client", "quote": self.text}],
        }]
        self.guide = OfflineGuide(self.rows, {"client": self.source}, EmptyRetriever())

    def test_match_uses_a_natural_alternate_question_and_cites_the_source(self):
        query = "What retry delay is configured for reopening a request?"
        passages = self.guide.rank(query, 2)
        self.assertEqual(passages, [Chunk("client", 0, len(self.text), self.text)])
        self.assertEqual(self.guide.answer(query, passages)["claims"],
                         [{"text": self.rows[0]["answer"], "citations": [1]}])

    def test_does_not_cite_a_passage_without_the_required_quote(self):
        mismatch = Chunk("client", 0, 15, "Set the retry")
        result = self.guide.answer(self.rows[0]["question"], [mismatch])
        self.assertTrue(result["abstained"])

    def test_does_not_use_a_near_match_about_an_unfamiliar_product(self):
        self.assertEqual(self.guide.rank("What retry delay is configured for Kubernetes liveness probes?", 2), [])

    def test_rejects_evidence_missing_from_its_source(self):
        wrong = {**self.rows[0], "evidence": [{"doc_id": "client", "quote": "missing"}]}
        with self.assertRaisesRegex(ValueError, "Gold quote"):
            OfflineGuide([wrong], {"client": self.source}, EmptyRetriever())
