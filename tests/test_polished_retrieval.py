import unittest

from raglab.core import Chunk
from raglab.retrieval import Hybrid


class FixedRanker:
    def __init__(self, chunks):
        self.chunks = tuple(chunks)

    def rank(self, query, k):
        return self.chunks[:k]


class HybridTests(unittest.TestCase):
    def test_shared_chunk_outranks_chunks_returned_by_only_one_retriever(self):
        keyword_only = Chunk("keyword", 0, 3, "one")
        dense_only = Chunk("dense", 0, 3, "two")
        shared = Chunk("shared", 0, 5, "three")
        retriever = Hybrid(FixedRanker([keyword_only, shared]), FixedRanker([dense_only, shared]))

        ranked = retriever.rank("question", k=3)

        self.assertEqual(ranked, [shared, dense_only, keyword_only])

    def test_pool_expands_to_four_times_k_for_deeper_shared_candidates(self):
        shared = Chunk("shared", 0, 6, "shared")
        keyword_candidates = [Chunk(f"keyword-{index}", 0, 4, "text") for index in range(23)]
        dense_candidates = [Chunk(f"dense-{index}", 0, 4, "text") for index in range(23)]
        retriever = Hybrid(FixedRanker([*keyword_candidates, shared]), FixedRanker([*dense_candidates, shared]))

        ranked = retriever.rank("question", k=6)

        self.assertEqual(len(ranked), 6)
        self.assertEqual(ranked[0], shared)

    def test_pool_considers_twenty_candidates_for_a_single_result(self):
        shared = Chunk("shared", 0, 6, "shared")
        keyword_candidates = [Chunk(f"keyword-{index}", 0, 4, "text") for index in range(19)]
        dense_candidates = [Chunk(f"dense-{index}", 0, 4, "text") for index in range(19)]
        retriever = Hybrid(FixedRanker([*keyword_candidates, shared]), FixedRanker([*dense_candidates, shared]))

        self.assertEqual(retriever.rank("question", k=1), [shared])

    def test_breaks_ties_by_document_id_and_source_offset(self):
        later = Chunk("a", 4, 8, "late")
        earlier = Chunk("a", 0, 4, "soon")
        keyword = FixedRanker([later, earlier])
        dense = FixedRanker([earlier, later])

        self.assertEqual(Hybrid(keyword, dense).rank("question", k=2), [earlier, later])
        self.assertEqual(Hybrid(dense, keyword).rank("question", k=2), [earlier, later])

    def test_rejects_nonpositive_k(self):
        with self.assertRaises(ValueError):
            Hybrid(FixedRanker([]), FixedRanker([])).rank("question", k=0)
