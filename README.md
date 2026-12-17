# PassageCheck

**RAG Answer Quality Lab**

A RAG evaluation lab for answering questions over 25 pinned FastAPI tutorials and checking whether the cited passages support each answer. BM25 and MiniLM search the same text chunks. Each evaluation row includes the reference answer, gold evidence, and retrieved passages.

PassageCheck compares keyword, semantic, and hybrid retrieval. It can expand retrieved context and check exact details against the cited text for either answer mode. [Model and retrieval report](MODEL_REPORT.md) · [Pipeline audit](MODEL_REPORT.md#pipeline-audit)

[Read the walkthrough and inspect the source passages](DEMO.md)

## Run the lab

From this directory, use Python 3.11 or 3.12. The first two commands require only the standard library.

```bash
python -m raglab ask "How do I override a dependency in a test?"
python -m raglab evaluate --split test --retriever bm25 --generator extractive
python -m pip install -r requirements.txt
python -m raglab evaluate --split test --retriever both --generator extractive --output results/run.json
python -m unittest discover -s tests -v
```

The first dense run downloads MiniLM into `.cache/embeddings`. Inference uses the local ONNX model and an in-memory cosine index. The extractive baseline returns a verbatim passage fragment with a numbered citation or abstains. It has no API dependency and can only select one fragment per answer. Use `--generator none` to measure retrieval alone.

### Browser demo

Run `npm ci` and `npm run build:ui` in the project directory to enable Motion and the shadcn Accordion. The Python-only demo includes a guide with native disclosures.

Run `python -m raglab.browser` from the project directory and open `http://127.0.0.1:8765`. The page defaults to **BM25** and **Evidence extracts**. Focused hybrid requires `requirements.txt`. The local model option appears when the browser server is configured for local inference. Answer modes withhold answers if a checked value or backticked identifier is absent from the cited passages. Select **View source** below an answer to inspect the evidence.

Open **Evaluation** to compare hit rate, evidence recall, and MRR on the saved benchmarks. The **Capacity benchmark** compares six retrievers and shows reviewed answer accuracy and claim support for both offline modes and local Qwen. Viewing the results requires no inference server.

For a lightweight demo, choose **Guide BM25** and **Guide answers**. This configuration uses source-backed FastAPI guide records and the extractive fallback with Python's standard library. The **Offline guide** and **Offline verification** views show its results on two separate sets. [Offline benchmark and limitations](MODEL_REPORT.md#offline-bm25-benchmarks)

The browser's **Example questions** menu includes beginner prompts. A short FastAPI overview from the same pinned documentation release supplements the browser corpus. The CLI benchmark uses the 25 tutorials recorded in its manifest.

### Hosted demo on Render and Oracle Cloud

Deploy this repository with its Render Blueprint. It builds the UI and includes the MiniLM model used by Focused hybrid. BM25, Guide BM25, and the saved benchmarks work before adding Qwen.

For hosted Qwen, use a dedicated Ubuntu 24.04 ARM64 VM in the Oracle tenancy's home region. Select an Always Free eligible `VM.Standard.A1.Flex` instance with 2 OCPUs, 12 GB of RAM, and a 50 GB boot volume. Point a public DNS hostname to the VM. Allow inbound TCP 80 and 443 in the OCI security rules and host firewall for Caddy. Keep SSH limited to your own address.

Copy `scripts/oracle-qwen.sh` to the VM and run `sudo bash oracle-qwen.sh your-model-hostname`. It verifies and runs the pinned Qwen3 4B Q4_K_M model behind HTTPS. In the Render service environment, add these settings and redeploy.

| Setting | Value |
| --- | --- |
| `QWEN_MODEL` | `qwen3-4b-q4-k-m` |
| `QWEN_URL` | The model's HTTPS origin, with no path |
| `QWEN_API_KEY` | The contents of `/etc/passagecheck-qwen/api-key` on the VM |

Select **Hosted model** in PassageCheck and ask an example question. For operational checks, use `sudo journalctl -u passagecheck-qwen -u caddy -n 50` on the VM.

### Local Qwen generation

The Windows x64 setup downloads a pinned Qwen2.5 1.5B Q4_K_M model and llama.cpp release into `.cache`, checks both SHA-256 hashes, and serves inference on loopback. Allow about 1.2 GB for the model and runtime downloads. Start the server in its own terminal. Choose `-Backend Vulkan` if you have a compatible GPU and driver, or `-Backend Cpu` for CPU inference. [Model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) · [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/b13335/tools/server/README.md)

```powershell
powershell -NoProfile -File scripts/local-model.ps1 -Backend Cpu
```

From a second terminal, enable the local model in the browser or run a command-line evaluation. The cache replays previously validated responses for the same model alias and request. If you replace the weights or runtime behind an existing alias, use a fresh cache directory to avoid replaying answers from the prior configuration. Omitting `--generation-cache` sends a new request on every run.

```powershell
python -m raglab.browser --local-model qwen2.5-1.5b-q4-k-m --generation-cache .cache/generation
python -m raglab evaluate --split test --retriever bm25 --generator local --local-model qwen2.5-1.5b-q4-k-m --generation-cache .cache/generation --output results/qwen-replay.json
python -m raglab evaluate --split test --retriever all --generator none
```

For the 4B model, start `powershell -NoProfile -File scripts/local-model.ps1 -Backend Vulkan -Model qwen3-4b -Port 8081`. The pinned Q4_K_M weights are approximately 2.5 GB. Start the browser with `--local-model qwen3-4b-q4-k-m --local-port 8081 --direct-prompt` to use cleaned documentation context and a prompt that asks for the exact requested facts. **Focused hybrid** gives each part of a compound question its own search and returns up to eight passages in the browser. [Qwen3 model and files](https://huggingface.co/Qwen/Qwen3-4B-GGUF)

Hybrid is unweighted reciprocal-rank fusion with rank constant 60. It combines BM25 and MiniLM ranks from the same chunks and deduplicates exact chunks. Expanded hybrid adds up to 20 words on each side of each ranked passage from the same source. Topic-aware hybrid gives BM25 document title terms, weights the MiniLM rank by 1.5, and expands each match by up to 35 words per side. `--retriever both` compares BM25 and MiniLM. `--retriever all` includes the hybrid variants and the experimental diversity ranker.

Use `--generator evidence-extractive` to select verbatim passages for separate parts of a question and require matching units when a question asks for an explicit quantity. This mode runs entirely offline. `--retriever topic` supplies the same stronger context to the offline, local Qwen, and optional Gemini answer modes.

### Optional Gemini generation

Set `GEMINI_API_KEY` and `GEMINI_MODEL` in your shell. Run the same evaluation command with `--generator gemini` and a separate output path. This sends each question and its retrieved excerpts to Gemini. The generator uses a shared grounded prompt, returns claims with citation ranks, and validates citation indices before rendering. A valid citation index alone says nothing about whether the passage supports the claim. This integration was tested with mocked responses. The published run uses the offline baseline. [Gemini structured output](https://aistudio.google.com/docs/structured-output)

## Evaluation protocol

- The dataset has 40 AI-drafted questions across two fixed splits. Each split has 17 answerable questions and three corpus-unanswerable questions. The benchmark spans were verified against the snapshot. The applicant has yet to audit them independently.
- The reference evidence records document IDs and source quotes. Whitespace is normalized once. A passage counts when a single retrieved chunk contains the full quote from its source. A quote that crosses every chunk boundary creates a measurable ceiling on retrieval, independently of the ranker.
- The primary comparison uses 100-word chunks with 35 words of overlap and top five results. Only the retriever changes. Use `--split tune` for experiments with `--chunk-size`, `--overlap`, or `--top-k` before running a fresh final evaluation.
- Hit@5 checks for at least one gold passage, evidence recall measures the fraction of gold passages found, and MRR@5 rewards finding the first gold passage earlier. All-evidence@5 checks if every gold passage was present. Retrieval averages exclude unanswerable questions.
- Answer review scores whether each factual claim follows from its cited text and separately checks whether the full answer correctly addresses the question. Abstentions have zero factual claims, so they enter the correctness and refusal metrics only. An abstention is correct when the corpus cannot answer the question. Unlabeled answers and claims are excluded from reviewed metrics.

### Score a reviewed run

```bash
python -m raglab review-template results/run.json --output results/my-labels.json
python -m raglab score results/run.json results/my-labels.json
```

For each row, match its `id` and `retriever` in the run report. Read each cited passage and set `claim_supported` for the corresponding claim to `true`, `false`, or `null` for unreviewed. Set `correct` by comparing the answer to the reference question and answer, or leave it `null`. Mark a relevant fragment incomplete if the requested conclusion or supporting conditions are absent. A correct answer can still miss a specific gold quote, and a faithful quote can still miss the question. The annotation file is bound to the exact source run by SHA-256.

## Results

The held-out run used the same extractive answerer for both rankers. The smallest group has only three questions, so read rates alongside counts. [Results table](results/summary.csv) · [Per-question evidence](results/held-out.json) · [Failure analysis](WRITEUP.md)

| Retriever | Hit@5 | Evidence recall@5 | MRR@5 | All evidence on multi-passage questions | Answered unanswerable | Refused answerable |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 10/17 | 58.8% | 0.436 | 2/5 | 2/3 | 0/17 |
| MiniLM | 11/17 | 58.8% | 0.471 | 2/5 | 2/3 | 0/17 |

The included claim-support and correctness labels come from a separate Codex-assisted review. They are exploratory and have no independent human agreement measurement. Recompute them with `python -m raglab score results/held-out.json results/review-labels.json`.

### Reproduce the pipeline audit

```bash
python -m raglab evaluate --questions data/audit-questions.jsonl --retriever all --generator extractive --output results/audit-retrieval.json
python -m raglab check-report results/qwen-paired.json --labels results/qwen-review-labels.json
python -m raglab ask "Can the status_code setting receive an HTTPStatus enum member?" --retriever contextual --evidence-check
```

`check-report` applies the literal check to saved answers and keeps retrieval fixed. With the matching review labels, it recalculates correctness, claim support, and both refusal rates. [Audit results and limitations](MODEL_REPORT.md#pipeline-audit)

The tutorial sources are from FastAPI 0.115.12. The manifest includes the exact revision and hashes, and the original MIT license accompanies the snapshot. [Pinned upstream tutorials](https://github.com/fastapi/fastapi/tree/628c34e0cae200564d191c95d7edea78c88c4b5e/docs/en/docs/tutorial) · [Corpus manifest](data/manifest.json) · [AI use](AI_USAGE.md)
