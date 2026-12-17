import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


PROJECT = Path(__file__).resolve().parents[1]


class EvaluateCliTests(unittest.TestCase):
    def run_raglab(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "raglab", *args],
            cwd=PROJECT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )

    def run_successfully(self, *args):
        result = self.run_raglab(*args)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def evaluate(self, *options):
        with TemporaryDirectory() as temporary:
            report_path = Path(temporary) / "report.json"
            self.run_successfully("evaluate", "--split", "test", "--retriever", "bm25",
                                  "--output", str(report_path), *options)
            return json.loads(report_path.read_text(encoding="utf-8"))

    def test_retrieval_only_report_evaluates_only_the_requested_split(self):
        expected_ids = {
            row["id"] for row in map(json.loads, (PROJECT / "data/questions.jsonl").read_text(encoding="utf-8").splitlines())
            if row["split"] == "test"
        }

        report = self.evaluate()

        self.assertEqual(report["settings"]["split"], "test")
        self.assertTrue(expected_ids)
        self.assertEqual({row["id"] for row in report["rows"]}, expected_ids)
        self.assertTrue(all(row["retriever"] == "bm25" for row in report["rows"]))
        for row in report["rows"]:
            with self.subTest(question_id=row["id"]):
                self.assertEqual(row["retrieval"] is not None, row["answerable"])

    def test_offline_generator_reports_abstentions_and_citations(self):
        report = self.evaluate("--generator", "extractive")

        self.assertEqual(report["settings"]["generator"], "extractive")
        self.assertTrue(any(row["claims"] for row in report["rows"]))
        for row in report["rows"]:
            with self.subTest(question_id=row["id"]):
                self.assertIsInstance(row["abstained"], bool)
                for claim in row["claims"]:
                    self.assertTrue(all(1 <= rank <= len(row["chunks"]) for rank in claim["citations"]))

    def test_ask_shows_the_source_of_a_cited_answer(self):
        question = "How do I make a query parameter optional with a default value?"

        result = json.loads(self.run_successfully("ask", question, "--top-k", "3"))

        self.assertEqual(result["question"], question)
        self.assertTrue(result["claims"])
        self.assertEqual(len(result["chunks"]), 3)
        sources = {chunk["rank"]: chunk for chunk in result["chunks"]}
        for claim in result["claims"]:
            for rank in claim["citations"]:
                with self.subTest(rank=rank):
                    self.assertIn(claim["text"], sources[rank]["text"])
                    self.assertTrue(sources[rank]["url"].startswith("https://fastapi.tiangolo.com/"))

    def test_partial_human_review_reports_exactly_the_labels_supplied(self):
        with TemporaryDirectory() as temporary:
            report_path = Path(temporary) / "report.json"
            labels_path = Path(temporary) / "labels.json"
            self.run_successfully("evaluate", "--generator", "extractive", "--output", str(report_path))
            self.run_successfully("review-template", str(report_path), "--output", str(labels_path))
            labels = json.loads(labels_path.read_text(encoding="utf-8"))
            reviewed = next(label for label in labels["labels"] if label["claim_supported"])
            reviewed["claim_supported"][0] = True
            reviewed["correct"] = False
            labels_path.write_text(json.dumps(labels), encoding="utf-8")

            scored = json.loads(self.run_successfully("score", str(report_path), str(labels_path)))

        metrics = scored["bm25"]["answers"]
        self.assertEqual(metrics["faithfulness"], 1)
        self.assertEqual(metrics["correctness"], 0)
        self.assertEqual(metrics["counts"]["reviewed_claims"], 1)
        self.assertEqual(metrics["counts"]["scored_correctness"], 1)

    def test_review_labels_are_rejected_after_the_report_changes(self):
        with TemporaryDirectory() as temporary:
            report_path = Path(temporary) / "report.json"
            labels_path = Path(temporary) / "labels.json"
            self.run_successfully("evaluate", "--generator", "extractive", "--output", str(report_path))
            self.run_successfully("review-template", str(report_path), "--output", str(labels_path))
            with report_path.open("a", encoding="utf-8") as stream:
                stream.write("\n")

            result = self.run_raglab("score", str(report_path), str(labels_path))

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("labels belong to another report", result.stderr)
