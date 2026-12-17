import unittest

from raglab.answering import _answer
from raglab.core import Chunk
from raglab.evidence_check import check_answer


class EvidenceCheckTests(unittest.TestCase):
    def test_a_number_in_a_different_context_is_not_a_supported_duration(self):
        chunk = Chunk("testing", 0, 42, "Install HTTPX. The example uses 10 tests.")
        answer = _answer([{"text": "The timeout is 10 seconds.", "citations": [1]}])

        checked = check_answer(answer, [chunk])

        self.assertTrue(checked["abstained"])
        self.assertEqual(checked["evidence_check"]["status"], "withheld")
        self.assertFalse(answer["abstained"])

    def test_a_cited_duration_accepts_equivalent_unit_spellings(self):
        chunk = Chunk("testing", 0, 24, "The timeout is 5 s.")
        answer = _answer([{"text": "The timeout is 5 seconds.", "citations": [1]}])
        checked = check_answer(answer, [chunk])
        self.assertFalse(checked["abstained"])
        self.assertEqual(checked["evidence_check"]["status"], "matched")

    def test_ignores_mkdocs_snippet_metadata_in_extracted_quotes(self):
        text = "Use TestClient. {* ../../testing.py hl[10,15] *}"
        answer = _answer([{"text": text, "citations": [1]}])
        checked = check_answer(answer, [Chunk("testing", 0, len(text), text)])
        self.assertEqual(checked["claims"], answer["claims"])

    def test_distinguishes_positive_and_negative_values(self):
        chunk = Chunk("query", 0, 28, "Use -5 as the default value.")
        answer = _answer([{"text": "The default value is 5.", "citations": [1]}])
        self.assertTrue(check_answer(answer, [chunk])["abstained"])

    def test_supported_status_code_and_identifier_are_preserved(self):
        chunk = Chunk("status", 0, 60, "HTTP 204 is No Content. The decorator accepts `status_code`.")
        answer = _answer([{"text": "Set `status_code` to HTTP 204.", "citations": [1]}])
        checked = check_answer(answer, [chunk])
        self.assertEqual(checked["claims"], answer["claims"])

    def test_checks_only_cited_passages_and_handles_out_of_range_citations(self):
        chunks = [Chunk("testing", 0, 15, "Setup TestClient"), Chunk("ref", 0, 40, "The timeout is 10 seconds.")]
        for ranks in ([1], [3]):
            answer = _answer([{"text": "The timeout is 10 seconds.", "citations": ranks}])
            with self.subTest(ranks=ranks):
                self.assertTrue(check_answer(answer, chunks)["abstained"])

    def test_prose_without_checkable_details_is_labeled_unchecked(self):
        chunk = Chunk("testing", 0, 27, "Read the testing tutorial.")
        answer = _answer([{"text": "The client uses an application.", "citations": [1]}])
        self.assertEqual(check_answer(answer, [chunk])["evidence_check"]["status"], "unchecked")


if __name__ == "__main__":
    unittest.main()
