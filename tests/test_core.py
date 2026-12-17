import unittest

from raglab.core import Chunk, Document, Evidence, chunk_documents, retrieval_metrics


class ChunkDocumentsTests(unittest.TestCase):
    def test_chunks_preserve_the_source_text_at_their_offsets(self):
        doc = Document("request-data", "One two three four five six seven.", "https://example.com/doc")

        chunks = chunk_documents([doc], size=3, overlap=1)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.doc_id == doc.id for chunk in chunks))
        for chunk in chunks:
            with self.subTest(offset=chunk.start):
                self.assertEqual(chunk.text, doc.text[chunk.start:chunk.end])

    def test_chunks_cover_the_end_of_a_document(self):
        doc = Document("source", "The final words must be indexed.", "https://example.com/doc")

        chunks = chunk_documents([doc], size=4, overlap=1)

        self.assertEqual(chunks[-1].end, len(doc.text))

    def test_rejects_overlap_that_prevents_forward_progress(self):
        doc = Document("source", "Arguments come from the query string.", "https://example.com/doc")

        with self.assertRaises(ValueError):
            chunk_documents([doc], size=5, overlap=5)


class RetrievalMetricsTests(unittest.TestCase):
    def test_second_position_has_hit_and_half_reciprocal_rank(self):
        doc = Document("query", "A query parameter is optional when it has a default.", "https://example.com/query")
        distractor = Chunk("body", 0, 12, "Request body")
        relevant = Chunk(doc.id, 0, len(doc.text), doc.text)

        metrics = retrieval_metrics(
            [distractor, relevant], [Evidence(doc.id, "when it has a default")], {doc.id: doc}, k=2
        )

        self.assertEqual(metrics, {"hit": 1, "recall": 1, "all_evidence": 1, "mrr": 0.5})

    def test_missing_one_gold_quote_still_counts_as_hit(self):
        doc = Document("query", "Query values may have defaults.", "https://example.com/query")
        other = Document("body", "Request body fields may also have defaults.", "https://example.com/body")
        evidence = [Evidence(doc.id, "Query values"), Evidence(other.id, "Request body fields")]
        ranked = [Chunk(doc.id, 0, len(doc.text), doc.text), Chunk(other.id, 0, len(other.text), other.text)]

        metrics = retrieval_metrics(ranked, evidence, {doc.id: doc, other.id: other}, k=1)

        self.assertEqual(metrics, {"hit": 1, "recall": 0.5, "all_evidence": 0, "mrr": 1})

    def test_partial_quote_does_not_count_as_retrieved_evidence(self):
        doc = Document("body", "Request body fields may also have defaults.", "https://example.com/body")
        partial = Chunk(doc.id, 0, 12, doc.text[:12])

        metrics = retrieval_metrics([partial], [Evidence(doc.id, "Request body fields")], {doc.id: doc}, k=1)

        self.assertEqual(metrics, {"hit": 0, "recall": 0, "all_evidence": 0, "mrr": 0})

    def test_unanswerable_questions_have_no_retrieval_metrics(self):
        self.assertIsNone(retrieval_metrics([], [], {}, k=5))


if __name__ == "__main__":
    unittest.main()
