"""Run a fixed-split comparison and score reviewed answers."""

import hashlib
import json
from dataclasses import asdict
from statistics import mean

from .core import Chunk, retrieval_metrics
from .evidence_check import CHECK_VERSION, check_answer
from .scoring import answer_metrics


def retrieved_sources(chunks, documents):
    return [{"rank": index, **asdict(chunk), "url": documents[chunk.doc_id].url}
            for index, chunk in enumerate(chunks, 1)]


def evaluate(questions, documents, rankers, answerer, top_k):
    rows = []
    for name, ranker in rankers.items():
        for case in questions:
            chunks = ranker.rank(case.question, top_k)
            row = {
                "id": case.id, "retriever": name, "question": case.question,
                "type": case.type, "answerable": bool(case.gold),
                "reference_answer": case.reference_answer, "gold": [asdict(item) for item in case.gold],
                "chunks": retrieved_sources(chunks, documents),
                "retrieval": retrieval_metrics(chunks, case.gold, documents, top_k),
            }
            if answerer is not None:
                row.update(answerer.answer(case.question, chunks))
            rows.append(row)
    return rows


def summarize(rows):
    summary = {}
    for retriever in dict.fromkeys(row["retriever"] for row in rows):
        group = [row for row in rows if row["retriever"] == retriever]
        judged = [row["retrieval"] for row in group if row["retrieval"] is not None]
        multi = [row["retrieval"]["all_evidence"] for row in group if len(row["gold"]) > 1]
        retrieval = {metric: mean(row[metric] for row in judged) if judged else None
                     for metric in ("hit", "recall", "all_evidence", "mrr")}
        retrieval.update(answerable_count=len(judged), multi_evidence_count=len(multi),
                         multi_all_evidence=mean(multi) if multi else None)
        answers = [row for row in group if "abstained" in row]
        summary[retriever] = {"retrieval": retrieval, "answers": answer_metrics(answers) if answers else None}
    return summary


def report_for_review(path):
    raw = path.read_bytes()
    report = json.loads(raw)
    if not report["rows"] or any("abstained" not in row for row in report["rows"]):
        raise ValueError("This report has no answers. Evaluate with an answer generator first.")
    normalized = raw.replace(b"\r\n", b"\n")
    # Keep legacy raw and Windows fingerprints valid after a Git checkout.
    variants = (normalized, raw, normalized.replace(b"\n", b"\r\n"))
    fingerprints = tuple(hashlib.sha256(value).hexdigest() for value in variants)
    return report, fingerprints


def review_template(path):
    report, fingerprints = report_for_review(path)
    return {"report_sha256": fingerprints[0], "labels": [
        {"id": row["id"], "retriever": row["retriever"], "claim_supported": [None] * len(row["claims"]),
         "correct": None, "note": ""} for row in report["rows"]
    ]}


def reviewed_rows(path, label_path):
    report, fingerprints = report_for_review(path)
    review = json.loads(label_path.read_text(encoding="utf-8"))
    if review["report_sha256"] not in fingerprints:
        raise ValueError("These labels belong to another report.")
    rows = {(row["retriever"], row["id"]): row for row in report["rows"]}
    seen = set()
    for label in review["labels"]:
        key = (label["retriever"], label["id"])
        if key in seen or key not in rows:
            raise ValueError(f"Duplicate or unknown answer label: {key}")
        seen.add(key)
        row = rows[key]
        claims = label["claim_supported"]
        correct = label["correct"]
        if len(claims) != len(row["claims"]) or any(type(value) not in (bool, type(None)) for value in claims):
            raise ValueError(f"Provide one boolean or null per claim: {key}")
        if type(correct) not in (bool, type(None)):
            raise ValueError(f"Correctness must be boolean or null: {key}")
        # Include only reviewed claims and answers in each metric's denominator.
        if any(value is not None for value in claims):
            row["supported_claims"] = sum(value is True for value in claims)
            row["total_claims"] = sum(value is not None for value in claims)
        if correct is not None:
            row["correct"] = correct
    return list(rows.values())


def score_review(path, label_path):
    return summarize(reviewed_rows(path, label_path))


def evaluation_dashboard(results_dir):
    """Read the published benchmarks and score their versioned answer reviews."""
    retrieval = []
    optional = {
        "accuracy-retrieval": ("accuracy_faithfulness", (
            ("evidence-extractive", "accuracy-baseline", "accuracy-baseline-review"),
            ("qwen3", "accuracy-qwen3", "accuracy-qwen3-review"))),
        "offline-guide-retrieval": ("offline_guide_faithfulness", (
            ("evidence-extractive", "offline-guide-baseline", "offline-guide-baseline-review"),
            ("offline", "offline-guide-focused", "offline-guide-focused-review"),
            ("guide", "offline-guide-answers", "offline-guide-answers-review"))),
        "offline-direct-retrieval": ("offline_verification_faithfulness", (
            ("evidence-extractive", "offline-direct-baseline", "offline-direct-baseline-review"),
            ("guide", "offline-direct-answers", "offline-direct-answers-review"))),
    }
    benchmarks = ("audit-retrieval", "held-out", "capacity-retrieval", *optional)
    for benchmark in benchmarks:
        path = results_dir / f"{benchmark}.json"
        if benchmark in optional and not path.is_file():
            continue
        report = json.loads(path.read_bytes())
        settings = report["settings"]
        rows = []
        for name, metrics in summarize(report["rows"]).items():
            hits = sum(row["retrieval"]["hit"] for row in report["rows"]
                       if row["retriever"] == name and row["retrieval"] is not None)
            rows.append({"retriever": name, "hits": hits, **metrics["retrieval"]})
        retrieval.append({"id": benchmark, "top_k": settings["top_k"],
                          "questions": settings["questions"], "rows": rows})

    original_runs = (("extractive", "held-out", "review-labels"), ("local", "qwen-paired", "qwen-review-labels"))
    capacity_runs = tuple((generator, f"capacity-{generator}", f"capacity-{generator}-review")
                          for generator in ("extractive", "evidence-extractive", "local"))
    dashboard = {"retrieval": retrieval,
                 "faithfulness": {"questions": retrieval[1]["questions"], "rows": reviewed_answer_metrics(results_dir, original_runs)},
                 "capacity_faithfulness": {"questions": retrieval[2]["questions"],
                                           "rows": reviewed_answer_metrics(results_dir, capacity_runs)}}
    for benchmark in retrieval:
        if benchmark["id"] not in optional:
            continue
        key, runs = optional[benchmark["id"]]
        available = [run for run in runs if (results_dir / f"{run[2]}.json").is_file()]
        dashboard[key] = {"questions": benchmark["questions"], "target": 15,
                          "rows": reviewed_answer_metrics(results_dir, available)}
    return dashboard


def reviewed_answer_metrics(results_dir, runs):
    reviewed = []
    for generator, run, labels in runs:
        summary = score_review(results_dir / f"{run}.json", results_dir / f"{labels}.json")
        reviewed.extend({"generator": generator, "retriever": name, **metrics["answers"]}
                        for name, metrics in summary.items())
    return reviewed


def replay_evidence_check(path, label_path=None):
    rows = reviewed_rows(path, label_path) if label_path else report_for_review(path)[0]["rows"]
    checked_rows = []
    decisions = []
    for row in rows:
        if "evidence_check" in row:
            raise ValueError("Use an unfiltered report to compare the evidence check.")
        chunks = [Chunk(item["doc_id"], item["start"], item["end"], item["text"]) for item in row["chunks"]]
        checked = check_answer({key: row[key] for key in ("answer", "abstained", "claims")}, chunks)
        assessment = checked["evidence_check"]
        updated = {**row, **checked}
        if assessment["status"] == "withheld":
            updated.pop("supported_claims", None)
            updated.pop("total_claims", None)
            if "correct" in row:
                updated["correct"] = not row["answerable"]
        checked_rows.append(updated)
        decisions.append({"id": row["id"], "retriever": row["retriever"], "answerable": row["answerable"],
                          "original_correct": row.get("correct"), **assessment})
    return {"evidence_check": CHECK_VERSION, "before": summarize(rows), "after": summarize(checked_rows),
            "decisions": decisions}
