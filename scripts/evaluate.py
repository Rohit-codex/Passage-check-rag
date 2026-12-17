"""Print submitted benchmark scores or rerun the offline guide evaluation."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from raglab.evaluation import score_review, summarize


ROOT = Path(__file__).resolve().parents[1]
OFFLINE_RUNS = (
    ("offline-guide-baseline", "bm25", "evidence-extractive", "BM25 + Evidence extracts", 5),
    ("offline-guide-answers", "guide", "guide", "Guide BM25 + Guide answers", 8),
)
RETRIEVER_NAMES = {"bm25": "BM25", "dense": "MiniLM", "guide": "Guide BM25"}


def load_report(path):
    return json.loads(path.read_bytes())


def retrieval_table(path):
    report = load_report(path)
    depth = report["settings"]["top_k"]
    print(f"| Retriever | Hit@{depth} | Evidence recall | MRR |")
    print("| --- | ---: | ---: | ---: |")
    for retriever, metrics in summarize(report["rows"]).items():
        if retriever in RETRIEVER_NAMES:
            retrieval = metrics["retrieval"]
            hits = sum(row["retrieval"]["hit"] for row in report["rows"]
                       if row["retriever"] == retriever and row["retrieval"] is not None)
            print(f"| {RETRIEVER_NAMES[retriever]} | {retrieval['hit']:.1%} "
                  f"({hits}/{retrieval['answerable_count']}) | {retrieval['recall']:.1%} | {retrieval['mrr']:.3f} |")


def review_table(runs):
    print("| Answer configuration | Passages requested | Faithfulness | Correctness |")
    print("| --- | ---: | ---: | ---: |")
    for run, labels, retriever, configuration in runs:
        report = ROOT / "results" / f"{run}.json"
        review = ROOT / "results" / f"{labels}.json"
        answers = score_review(report, review)[retriever]["answers"]
        counts = answers["counts"]
        depth = load_report(report)["settings"]["top_k"]
        print(f"| {configuration} | {depth} | {answers['faithfulness']:.1%} "
              f"({counts['supported_claims']}/{counts['reviewed_claims']} claims) | {answers['correctness']:.1%} "
              f"({counts['correct_answers']}/{counts['scored_correctness']} questions) |")


def saved_results():
    print("## Held-out benchmark\n")
    retrieval_table(ROOT / "results" / "held-out.json")
    print()
    review_table((("held-out", "review-labels", "bm25", "BM25 + Extractive baseline"),
                  ("held-out", "review-labels", "dense", "MiniLM + Extractive baseline")))
    print("\n## Offline guide benchmark\n")
    retrieval_table(ROOT / "results" / "offline-guide-retrieval.json")
    print()
    review_table(tuple((run, f"{run}-review", retriever, name)
                       for run, retriever, _, name, _ in OFFLINE_RUNS))
    print("\nFaithfulness and correctness use the submitted Codex-assisted review labels.")


def run_cli(*arguments):
    subprocess.run((sys.executable, "-m", "raglab", *arguments), cwd=ROOT,
                   stdout=subprocess.DEVNULL, check=True)


def rerun_offline(output_dir):
    output_dir.mkdir(parents=True)
    retrieval_report = output_dir / "offline-guide-retrieval.json"
    settings = ("evaluate", "--questions", "data/offline-guide-test.jsonl", "--split", "test",
                "--chunk-size", "100", "--overlap", "35")
    run_cli(*settings, "--retriever", "offline", "--generator", "none", "--top-k", "8",
            "--output", str(retrieval_report))

    for run, retriever, generator, _, depth in OFFLINE_RUNS:
        report = output_dir / f"{run}.json"
        run_cli(*settings, "--retriever", retriever, "--generator", generator, "--top-k", str(depth),
                "--evidence-check", "--output", str(report))
        run_cli("review-template", str(report), "--output", str(output_dir / f"{run}-review-template.json"))

    print("## Fresh offline guide run\n")
    retrieval_table(retrieval_report)
    print(f"\nWrote the per-question reports and blank review templates to {output_dir}.")
    print("Complete the new review templates before scoring faithfulness or correctness.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun-offline", action="store_true", help="Regenerate the offline guide benchmark")
    parser.add_argument("--output-dir", type=Path, help="New directory for fresh reports (default: .cache/evaluation)")
    args = parser.parse_args()
    if args.output_dir is not None and not args.rerun_offline:
        parser.error("--output-dir requires --rerun-offline")
    try:
        if args.rerun_offline:
            rerun_offline((args.output_dir or Path(".cache/evaluation")).resolve())
        else:
            saved_results()
    except FileExistsError as error:
        parser.exit(1, f"Choose a new --output-dir to preserve existing reports: {error.filename}\n")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
