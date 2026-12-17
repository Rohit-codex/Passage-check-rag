import hashlib
import json
from pathlib import Path
import unittest

from raglab.core import load_documents, load_questions


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class DatasetTests(unittest.TestCase):
    def test_manifest_contains_a_pinned_snapshot_of_each_source(self):
        manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))

        self.assertRegex(manifest["source_commit"], r"^[0-9a-f]{40}$")
        self.assertGreaterEqual(len(manifest["documents"]), 20)
        source_ids = [entry["id"] for entry in manifest["documents"]]
        self.assertEqual(len(set(source_ids)), len(source_ids))
        for entry in manifest["documents"]:
            with self.subTest(doc_id=entry["id"]):
                content = (DATA_DIR / entry["path"]).read_bytes().replace(b"\r\n", b"\n")
                self.assertEqual(hashlib.sha256(content).hexdigest(), entry["sha256"])

    def test_each_expected_passage_is_present_in_the_pinned_source(self):
        manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
        source_texts = {
            entry["id"]: " ".join((DATA_DIR / entry["path"]).read_text(encoding="utf-8").split())
            for entry in manifest["documents"]
        }

        for line in (DATA_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            with self.subTest(question_id=row["id"]):
                if row["type"] == "unanswerable":
                    self.assertEqual(row["gold"], [])
                    self.assertIsNone(row["reference_answer"])
                    continue
                self.assertTrue(row["gold"])
                self.assertTrue(row["reference_answer"])
                for evidence in row["gold"]:
                    self.assertIn(" ".join(evidence["quote"].split()), source_texts[evidence["doc_id"]])

    def test_held_out_and_tuning_splits_have_distinct_questions_and_mixed_types(self):
        rows = [json.loads(line) for line in (DATA_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
        questions = [" ".join(row["question"].casefold().split()) for row in rows]

        self.assertEqual(len(questions), len(set(questions)))
        self.assertEqual(len(rows), len({row["id"] for row in rows}))
        self.assertEqual({row["split"] for row in rows}, {"tune", "test"})
        for split in ("tune", "test"):
            with self.subTest(split=split):
                question_types = {row["type"] for row in rows if row["split"] == split}
                self.assertTrue({"fact", "paraphrase", "multi_evidence", "unanswerable"} <= question_types)

    def test_accuracy_benchmark_is_separate_and_has_twenty_valid_questions(self):
        corpus, _ = load_documents(DATA_DIR)
        accuracy = load_questions(DATA_DIR, corpus, DATA_DIR / "accuracy-questions.jsonl")
        previous = [question for name in ("questions", "audit-questions", "capacity-questions")
                    for question in load_questions(DATA_DIR, corpus, DATA_DIR / f"{name}.jsonl")]
        self.assertEqual(len(accuracy), 20)
        self.assertEqual({question.split for question in accuracy}, {"test"})
        self.assertEqual(sum(not question.gold for question in accuracy), 3)
        self.assertTrue({question.question.casefold() for question in accuracy}.isdisjoint(
            question.question.casefold() for question in previous))
