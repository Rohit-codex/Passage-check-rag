# What failed and why

PassageCheck compared BM25 and MiniLM on 20 fixed questions over 25 FastAPI tutorials. Both retrievers indexed the same 337 chunks and passed five passages to the same extractive answerer. Seventeen questions had reference evidence and three asked for details absent from the corpus.

**Retrieval found partial evidence.** MiniLM hit 11/17 answerable questions and BM25 hit 10/17. Both recalled 58.8% of the reference evidence and found every required passage for only 2/5 multi-passage questions. On `test-16`, MiniLM found one of two passages about omitting a path parameter and a query flag. Hit@5 counted it as a hit. The required evidence for one part was still missing.

**Good retrieval still produced the wrong answer.** On `test-04`, MiniLM ranked the gold passage first when asked what happens if a helper raises `HTTPException`. The answerer copied a nearby sentence about registering a Starlette exception handler. The citation supported the selected sentence, and the sentence missed the requested behavior. The Codex-assisted review supported all 19 emitted claims per retriever but judged 4/20 BM25 answers and 6/20 MiniLM answers correct. [Saved run](../results/held-out.json)

**Exact evidence matching exposed a chunk boundary.** The annotated quote for `test-09` crossed a boundary. MiniLM retrieved text about spooled files, but no indexed chunk contained the full reference quote, and the answer omitted the requested choice of `UploadFile`. Testing larger overlap or shorter reference spans on the tuning split would help distinguish chunking misses from ranking misses.

**The extractor answered when the corpus lacked the detail.** Both retrievers led to answers on two of the three unanswerable questions. On `test-19`, neither cited passage specified the exact spool threshold in bytes. Word overlap had surfaced related passages without establishing the requested value.

**The offline guide varied by benchmark.** On the separate verification set, Guide BM25 hit 17/17 answerable questions. Guide answers earned 19/19 supported claims and 5/20 correct answers. Several outputs quoted a neighboring detail or answered one part of a compound question. [Verification labels](../results/offline-direct-answers-review.json)

These small benchmarks and reviews are Codex-assisted. One answerable question changes Hit@5 by roughly six percentage points. The next controlled comparison would fix retrieval while changing the answerer and use independent reviewers for claim support and correctness.
