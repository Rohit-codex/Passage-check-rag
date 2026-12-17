import unittest

from raglab.scoring import answer_metrics


class AnswerMetricsTests(unittest.TestCase):
    def test_scores_unanswerable_and_answerable_refusals_separately(self):
        rows = [
            {"answerable": True, "abstained": False},
            {"answerable": True, "abstained": False},
            {"answerable": True, "abstained": True},
            {"answerable": False, "abstained": False},
            {"answerable": False, "abstained": True},
        ]

        metrics = answer_metrics(rows)

        self.assertAlmostEqual(metrics["false_answer_rate"], 0.5)
        self.assertAlmostEqual(metrics["false_abstention_rate"], 1 / 3)

    def test_missing_judgments_stay_unmeasured(self):
        metrics = answer_metrics([{"answerable": True, "abstained": False}])

        self.assertIsNone(metrics["faithfulness"])
        self.assertIsNone(metrics["correctness"])
        self.assertIsNone(metrics["false_answer_rate"])

    def test_scores_claim_support_independently_from_answer_correctness(self):
        rows = [
            {
                "answerable": True,
                "abstained": False,
                "supported_claims": 2,
                "total_claims": 2,
                "correct": False,
            }
        ]

        metrics = answer_metrics(rows)

        self.assertEqual(metrics["faithfulness"], 1)
        self.assertEqual(metrics["correctness"], 0)
