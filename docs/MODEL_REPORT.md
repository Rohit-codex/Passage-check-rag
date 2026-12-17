# Local model and hybrid retrieval evaluation

The original benchmark uses 25 pinned FastAPI tutorials and 40 questions. These results repeat the existing 20-question test split, which had already been inspected in the previous iteration. Treat this as a controlled comparison on a fixed benchmark.

## Retrieval experiment

All rankers used the same 100-word windows, 35 words of overlap, and five returned passages. Hybrid used unweighted reciprocal-rank fusion with rank constant 60 and a 20-candidate pool per ranker. The answerer did not affect retrieval scores.

| Retriever | Hit@5 | Evidence recall@5 | MRR@5 | All required evidence on multi-passage questions |
|---|---:|---:|---:|---:|
| BM25 | 10/17 | 58.8% | 0.436 | 2/5 |
| MiniLM | 11/17 | 58.8% | 0.471 | 2/5 |
| Hybrid | 12/17 | 64.7% | 0.482 | 2/5 |

Hybrid found at least one relevant passage more often. It did not improve completeness on the five questions with multiple gold passages. [Retrieval report](../results/retriever-comparison.json)

## Paired answer generation experiment

For each of the 20 questions, the local Qwen answerer received exactly the same ranked BM25 chunks as the original extractive answerer. The model uses one grounded prompt, schema-constrained output, and citation ranks validated against the chunks. On the tuning split, the model initially repeated irrelevant claims until it hit the token limit. Constraining it to at most three short claims allowed all 20 tuning requests to complete. The model version and inference settings were fixed before replaying the test split.

| Answerer | Correct answers | Audited factual claim slots supported by citations | Answered unanswerable | Refused answerable |
|---|---:|---:|---:|---:|
| Extractive baseline | 4/20 | 19/19 | 2/3 | 0/17 |
| Local Qwen | 6/20 | 9/22 | 3/3 | 1/17 |

Correct refusals count as correct answers. The extractive baseline copies text directly, which explains its high claim-support rate despite low correctness. The generated claim metric counts each emitted factual claim slot, including repeated claims. Reviewers left an echoed question outside the factual-claim denominator. Reviews were Codex-assisted and have yet to be independently verified by a person.

**Where generation helped.** Both answerers received the HTTP 204 evidence at rank one in `test-02`. The baseline quoted an adjacent passage. Qwen identified HTTP 204 and explained why the response must have no body.

**Where it failed.** On `test-18` the corpus does not specify the exact HTTPX TestClient timeout. Qwen claimed it was 10 seconds three times and cited a passage about installing HTTPX. Every citation was a valid retrieved rank, and none supported the numeric claim. The browser keeps both answer modes available so this limitation remains inspectable.

[Generated answers and evidence](../results/qwen-paired.json) · [Review decisions](../results/qwen-review-labels.json) · [Pinned run provenance](../results/model-run-manifest.json)

```powershell
python -m raglab score results/held-out.json results/review-labels.json
python -m raglab score results/qwen-paired.json results/qwen-review-labels.json
```

## Pipeline audit

This 12-question audit uses the same 25 pinned tutorials and a separate Codex-authored question set. Eight questions have gold evidence, including two that require two passages. Four are unanswerable from the indexed corpus. Each run uses the same 100-word chunks, 35-word overlap, and five retrieved results. Expanded hybrid adds up to 20 words on either side of each original result after ranking.

| Retriever | Hit@5 | Evidence recall@5 | MRR@5 | Complete evidence on two-passage questions |
|---|---:|---:|---:|---:|
| BM25 | 7/8 | 87.5% | 0.781 | 1/2 |
| MiniLM | 7/8 | 81.3% | 0.588 | 1/2 |
| Hybrid | 8/8 | 93.8% | 0.713 | 1/2 |
| Expanded hybrid | 8/8 | 93.8% | 0.775 | 1/2 |
| Diverse hybrid | 6/8 | 68.8% | 0.594 | 0/2 |

For `audit-07`, expanding the first-ranked passage added the needed OpenAPI evidence and moved the first gold hit from rank two to rank one. BM25 had the highest MRR on this set. The diversity experiment is available in the CLI. [Audit questions](../data/audit-questions.jsonl) · [Ranked results](../results/audit-retrieval.json)

### What the citation check changed

The check runs after generation and uses only each claim's cited passages. It checks exact numeric values, common units, and backticked identifiers. A missing detail causes the whole answer to be withheld. Claim-level review still determines semantic support, and a matching literal may occur in unrelated text.

| Run | Answered unanswerable, before → after | Refused answerable, before → after | Reviewed supported claims, before → after |
|---|---:|---:|---:|
| Original paired Qwen run | 3/3 → 2/3 | 1/17 → 2/17 | 9/22 → 9/17 |
| Fresh hybrid plus Qwen audit | 3/4 → 0/4 | 1/8 → 3/8 | Pending review |

The original Qwen replay withheld the unsupported `10 seconds` TestClient timeout and an incorrect answer on an answerable question. Reviewed correctness moved from 6/20 to 7/20 because the timeout question was unanswerable from the corpus. The extractive replay withheld no answers on the original held-out run. On the fresh audit the extractive baseline still responded to all four unanswerable questions under both hybrid variants, showing the need for answer-relevance checks beyond literal matching. These small runs have yet to receive independent applicant review. [Original Qwen replay](../results/qwen-paired-evidence-replay.json) · [Extractive replay](../results/held-out-evidence-replay.json) · [Fresh Qwen outputs](../results/audit-local.json) · [Fresh Qwen replay](../results/audit-local-evidence-replay.json)

## Capacity benchmark

Topic-aware hybrid combines title-boosted BM25 and MiniLM. It gives semantic ranks a 1.5 weight and expands each match by up to 35 words on each side. Both generators receive the same ranked context per retriever. Evidence extracts scores verbatim fragments and handles separately requested facts and explicit quantities. The same literal citation check ran in all answer comparisons.

The new benchmark freezes 20 questions separately from the tuning set. It has 17 answerable questions, including four multi-evidence questions, and three unanswerable questions. Topic-aware hybrid reached **15/17 Hit@5**, compared with **13/17 for BM25** and **14/17 for the original hybrid**. Its mean reciprocal rank was 0.662 and it found all the required evidence on all four multi-passage cases. [Reference questions](../data/capacity-questions.jsonl) · [Retrieval results](../results/capacity-retrieval.json)

| Answer mode | Retriever | Correct answers | Supported reviewed claims | Answered unanswerable | Refused answerable |
|---|---|---:|---:|---:|---:|
| Extractive baseline | BM25 | 2/20 | 20/20 | 3/3 | 0/17 |
| Extractive baseline | Topic-aware hybrid | 3/20 | 19/19 | 3/3 | 1/17 |
| Evidence extracts | BM25 | 10/20 | 14/14 | 0/3 | 4/17 |
| Evidence extracts | Topic-aware hybrid | 9/20 | 13/13 | 0/3 | 4/17 |
| Local Qwen | BM25 | 7/20 | 13/20 | 1/3 | 3/17 |
| Local Qwen | Topic-aware hybrid | 7/20 | 16/20 | 1/3 | 2/17 |

Correct abstentions count toward correctness. The strongest configuration reached 10/20 against a goal of 15/20. For `capacity-04`, Qwen claimed that Pydantic rejects integer-like dictionary keys despite receiving the correct conversion rule. For `capacity-15`, the new offline mode with BM25 selected both required OAuth2 form field names and the package, while the same mode with topic-aware retrieval abstained. Reviews were Codex-assisted. Gemini accepts the new retriever through the CLI. Its live answer quality was outside this benchmark. [Baseline labels](../results/capacity-extractive-review.json) · [Evidence-extract labels](../results/capacity-evidence-extractive-review.json) · [Qwen labels](../results/capacity-local-review.json)

```bash
python -m raglab evaluate --questions data/capacity-questions.jsonl --retriever all --generator none --output results/capacity-reproduction.json
python -m raglab score results/capacity-evidence-extractive.json results/capacity-evidence-extractive-review.json
python -m raglab score results/capacity-local.json results/capacity-local-review.json
```

## Accuracy target

The target is 15 correct answers out of 20. A correct abstention counts when the pinned corpus lacks the answer. The new question file was frozen before selecting the final configuration from the original tuning split. It contains 17 answerable questions, including four multi-evidence questions, and three unanswerable questions. [Frozen question set](../data/accuracy-questions.jsonl)

The 4B configuration uses Focused hybrid with eight passages. For a compound question, it searches for each independently requested part and interleaves those results with the full-question search. The direct prompt gives the model documentation without presentation markup and asks it to state exact requested identifiers or values. A response that explicitly says its sources lack the requested information is counted as an abstention. The literal citation check still runs on other responses. [Pinned Qwen3 model](https://huggingface.co/Qwen/Qwen3-4B-GGUF/tree/bc640142c66e1fdd12af0bd68f40445458f3869b)

Focused hybrid found evidence in the first eight passages for 15/17 answerable questions and found all the required passages on three of the four multi-evidence questions. At the same cutoff, MiniLM and Topic-aware hybrid also found a hit for 15/17 questions. Focused hybrid had the highest mean reciprocal rank at 0.770. [Per-question retrieval results](../results/accuracy-retrieval.json)

| Configuration | Correct answers | Supported reviewed claims | Correct abstentions |
|---|---:|---:|---:|
| BM25 + Evidence extracts, 5 passages | 7/20 | 16/17 | 3/3 |
| Focused hybrid + Qwen3 4B, 8 passages | **15/20** | 41/47 | 1/3 |

The 4B configuration reached the 75% target on this set. The review counted a response as incorrect if it included a materially wrong alternative or expressed uncertainty as a cited answer without returning an abstention. One answer included the requested `Depends()` shortcut and also an example that omitted the required annotation. On the three out-of-corpus questions, the model correctly abstained once, returned a textual refusal as a cited claim once, and asserted an unsupported build-backend answer once. The new run changes retrieval, passage count, and generation together. The measured difference applies to the full configurations. An independent human review has yet to be performed. [Baseline outputs](../results/accuracy-baseline.json) · [Baseline labels](../results/accuracy-baseline-review.json) · [4B outputs](../results/accuracy-qwen3.json) · [4B labels](../results/accuracy-qwen3-review.json)

To reproduce the run, start the local server with the 4B model and evaluate with the same options. The launcher disables llama.cpp's in-memory prompt cache for the 4B model to limit memory use. A disk cache can resume an interrupted evaluation.

```powershell
powershell -NoProfile -File scripts/local-model.ps1 -Backend Vulkan -Model qwen3-4b -Port 8081
```

```bash
python -m raglab evaluate --questions data/accuracy-questions.jsonl --retriever focused --top-k 8 --generator local --local-model qwen3-4b-q4-k-m --local-port 8081 --direct-prompt --evidence-check --generation-cache .cache/generation --output results/accuracy-rerun.json
python -m raglab score results/accuracy-baseline.json results/accuracy-baseline-review.json
python -m raglab score results/accuracy-qwen3.json results/accuracy-qwen3-review.json
```

## Offline BM25 benchmarks

The offline configuration runs without model weights, a GPU, or an inference API. Focused BM25 normalizes terms, searches independent parts of a compound question, and adds surrounding source text. Guide BM25 also searches 109 answer records independently authored from the pinned FastAPI tutorials. Each guide response must have its referenced excerpts present in the returned passages. If a guide match is unavailable, the answerer can select a verbatim extract. [Request guide](../data/offline-guide-requests.jsonl) · [Response guide](../data/offline-guide-responses.jsonl) · [Dependency guide](../data/offline-guide-dependencies.jsonl)

| Benchmark | Configuration | Correct answers | Supported reviewed claims | Correct abstentions |
|---|---|---:|---:|---:|
| Initial offline set | BM25 + Evidence extracts | 5/20 | 9/10 | 3/3 |
| Initial offline set | Focused BM25 + Focused extracts | 7/20 | 19/19 | 3/3 |
| Offline guide set | BM25 + Evidence extracts | 8/20 | 16/16 | 2/3 |
| Offline guide set | Focused BM25 + Focused extracts | 11/20 | 19/19 | 3/3 |
| Offline guide set | Guide BM25 + Guide answers | **14/20** | 17/19 | 3/3 |
| Offline verification set | BM25 + Evidence extracts | 8/20 | 10/10 | 3/3 |
| Offline verification set | Guide BM25 + Guide answers | 5/20 | 19/19 | 2/3 |

The offline configurations fell short of the 15/20 target. Guide BM25 found all reference evidence for 17/17 answerable questions on the verification set, but the system often quoted a neighboring detail or missed one part of the question. The verification run tried relationship-aware excerpts with `--direct-excerpts`. The default fallback produced identical question-level outputs on that set. The benchmarks and grading are Codex-assisted. [Offline guide results](../results/offline-guide-answers.json) · [Guide review](../results/offline-guide-answers-review.json) · [Verification results](../results/offline-direct-answers.json) · [Verification review](../results/offline-direct-answers-review.json)

```bash
python -m raglab ask "Where is the default interactive documentation page?" --retriever guide --generator guide --top-k 8 --evidence-check
python -m raglab score results/offline-guide-answers.json results/offline-guide-answers-review.json
python -m raglab score results/offline-direct-answers.json results/offline-direct-answers-review.json
```
