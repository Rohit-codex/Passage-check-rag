import unittest

from raglab.core import Chunk, Document, retrieval_metrics, Evidence
from raglab.retrieval import ContextualHybrid, DiverseHybrid


class RankedChunks:
    def __init__(self, chunks):
        self.chunks = chunks

    def rank(self, question, limit):
        return self.chunks[:limit]


class DiverseHybridTests(unittest.TestCase):
    def test_defers_overlapping_chunks_to_leave_room_for_other_evidence(self):
        first = Chunk("forms", 0, 100, "start")
        overlapping = Chunk("forms", 65, 165, "middle")
        independent = Chunk("forms", 235, 330, "end")
        other_doc = Chunk("body", 10, 80, "different")
        candidates = RankedChunks([first, overlapping, independent, other_doc])
        ranker = DiverseHybrid(candidates, candidates)

        self.assertEqual(ranker.rank("form data", 3), [first, independent, other_doc])
        self.assertEqual(ranker.rank("form data", 4), [first, independent, other_doc, overlapping])

    def test_surrounding_context_can_recover_evidence_across_an_original_boundary(self):
        text = "alpha  beta gamma delta epsilon"
        document = Document("doc", text, "https://example.com")
        anchor = Chunk("doc", text.index("gamma"), text.index(" epsilon"), "gamma delta")
        ranker = ContextualHybrid(RankedChunks([anchor]), {"doc": document}, context_words=1)
        evidence = [Evidence("doc", "beta gamma")]

        self.assertEqual(retrieval_metrics([anchor], evidence, {"doc": document}, 1)["hit"], 0)
        [wider] = ranker.rank("gamma", 1)
        self.assertEqual(wider.text, "beta gamma delta epsilon")
        self.assertEqual(wider.text, text[wider.start:wider.end])
        self.assertEqual(retrieval_metrics([wider], evidence, {"doc": document}, 1)["hit"], 1)


if __name__ == "__main__":
    unittest.main()
