import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from raglab.evaluation import score_review


ROOT = Path(__file__).resolve().parents[1]


class EvaluationScriptTests(unittest.TestCase):
    def run_script(self, *arguments):
        return subprocess.run(
            (sys.executable, "scripts/evaluate.py", *arguments), cwd=ROOT, check=True,
            capture_output=True, text=True, encoding="utf-8",
        ).stdout

    def test_saved_tables_include_retrieval_and_reviewed_answer_counts(self):
        output = self.run_script()
        self.assertIn("| BM25 | 58.8% (10/17) |", output)
        self.assertIn("| Guide BM25 | 94.1% (16/17) |", output)
        self.assertIn("89.5% (17/19 claims)", output)
        self.assertIn("70.0% (14/20 questions)", output)

    def test_offline_rerun_reproduces_retrieval_and_creates_an_unscored_review(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "new-run"
            self.run_script("--rerun-offline", "--output-dir", str(output_dir))
            retrieval = "offline-guide-retrieval.json"
            submitted = json.loads((ROOT / "results" / retrieval).read_bytes())
            fresh = json.loads((output_dir / retrieval).read_bytes())
            self.assertEqual(fresh["summary"], submitted["summary"])

            answers = score_review(
                output_dir / "offline-guide-answers.json",
                output_dir / "offline-guide-answers-review-template.json",
            )["guide"]["answers"]
            self.assertIsNone(answers["faithfulness"])
            self.assertIsNone(answers["correctness"])
