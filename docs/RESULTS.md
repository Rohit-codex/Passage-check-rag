# Benchmark results

## Controlled retrieval comparison

The original test split contains 20 questions over 25 pinned FastAPI tutorials. Seventeen questions have reference evidence and three are unanswerable from the corpus. The run holds the corpus, 100-word chunks, 35-word overlap, five retrieved passages, and extractive answerer fixed. The retriever is the only change.

| Retriever | Hit@5 | Evidence recall@5 | MRR@5 | All evidence on multi-passage questions | Supported claims | Correct answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 58.8% (10/17) | 58.8% | 0.436 | 2/5 | 100% (19/19) | 4/20 |
| MiniLM | 64.7% (11/17) | 58.8% | 0.471 | 2/5 | 100% (19/19) | 6/20 |

Both configurations answered two of the three unanswerable questions and abstained on none of the 17 answerable questions. MiniLM found at least one supporting passage for one additional question. Both retrievers covered the complete evidence for two of the five questions that required more than one passage. [CSV](../results/summary.csv) · [Saved run](../results/held-out.json) · [Reviewed labels](../results/review-labels.json)

## Offline guide benchmark

The evaluation script reports these two browser configurations on a separate 20-question set. Retrieval metrics use a common cutoff of eight. Answer scores come from the corresponding browser configurations, which pass five passages to Evidence extracts and up to eight to Guide answers. These scores reflect changes in retrieval, context size, and answer mode.

| Configuration | Hit@8 | Evidence recall@8 | MRR@8 | Supported claims | Correct answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 + Evidence extracts | 76.5% (13/17) | 70.6% | 0.495 | 100% (16/16) | 8/20 |
| Guide BM25 + Guide answers | 94.1% (16/17) | 94.1% | 0.743 | 89.5% (17/19) | 14/20 |

On the separate offline verification set, Guide BM25 reached 17/17 Hit@8, while Guide answers earned 19/19 supported claims and 5/20 correct answers. The separate Accuracy benchmark recorded 15/20 correct answers and 41/47 supported claims for Focused hybrid with Qwen3 4B. [Offline retrieval](../results/offline-guide-retrieval.json) · [Verification labels](../results/offline-direct-answers-review.json) · [Full experiment report](MODEL_REPORT.md)

## How the harness scores results

- **Hit@k** counts an answerable question as a hit if the top k results contain at least one annotated source passage. A retrieved chunk must contain the full normalized reference quote from the same document.
- **Evidence recall** measures how much of the reference evidence was retrieved. **MRR** is the mean of one divided by the rank of the first hit, with zero for misses. Retrieval averages exclude unanswerable questions.
- **Faithfulness** is the share of reviewed factual claims supported by their cited passages. **Correctness** scores whether the full answer addresses the question. A correct abstention counts toward correctness and contributes no factual claims.

The datasets and answer reviews are Codex-assisted and have yet to receive independent human review. See the [one-page failure analysis](FAILURE_ANALYSIS.md) for specific cases. Reproduce the checks from the [README](../README.md#run-the-evaluation).
