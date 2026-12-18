# PassageCheck

**RAG Answer Quality Lab**

[Try the live app](https://passagecheck.onrender.com/) · [Watch the 2-minute demo on Google Drive](https://drive.google.com/file/d/1owxqRc7kwPbne3_wTwrZibyuDrcGqQ0F/view?usp=sharing)

PassageCheck answers questions over 25 pinned FastAPI tutorials and shows the passages behind each answer. The evaluation harness compares keyword and semantic retrieval on the same question set, then checks whether the retrieved evidence supports the answer's claims.

| Submission deliverable | Location |
| --- | --- |
| Run the lab | [Setup and usage](#run-the-lab) |
| Reproduce the benchmark | [Evaluation script](scripts/evaluate.py) · [Run commands](#run-the-evaluation) |
| Read the measured results | [Results table](docs/RESULTS.md) · [CSV](results/summary.csv) |
| Read what failed and why | [One-page failure analysis](docs/FAILURE_ANALYSIS.md) |

## Run the lab

From the repository root, use Python 3.11 or 3.12 and Node.js 22. A virtual environment is recommended.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
npm ci
npm run build:ui
python -m raglab.browser
```

Open [PassageCheck locally](http://127.0.0.1:8765/) and choose a question or type your own. **View source** reveals cited passages. **Evaluation** displays the saved benchmarks. The first semantic retrieval run downloads MiniLM into `.cache/embeddings`. BM25 and Guide BM25 can answer without a generation server.

For a quick command-line run:

```bash
python -m raglab ask "How do I override a dependency in a test?"
python -m unittest discover -s tests -v
```

## Run the evaluation

The submission script prints saved results for the controlled retrieval comparison and the offline browser configurations. Pass `--rerun-offline` to regenerate the offline benchmark's retrieval and answers and create fresh review templates.

```bash
python scripts/evaluate.py
python scripts/evaluate.py --rerun-offline --output-dir .cache/evaluation
```

To reproduce the controlled BM25 and MiniLM comparison on the original test split, run:

```bash
python -m raglab evaluate --split test --retriever both --generator extractive --chunk-size 100 --overlap 35 --top-k 5 --output results/run.json
python -m raglab score results/held-out.json results/review-labels.json
```

The first command reruns the fixed BM25 and MiniLM comparison and saves ranked evidence, answers, and retrieval metrics. The second calculates faithfulness and correctness from the included annotations for the archived run. Each review is bound to its exact report, so use a new annotation sheet for a new run.

```bash
python -m raglab review-template results/run.json --output results/my-labels.json
```

Read each answer and its citations. Set each `claim_supported` value to `true`, `false`, or `null` for unreviewed claims. Set `correct` by comparing the full answer with the reference. Then run `python -m raglab score results/run.json results/my-labels.json`. See the [results and scoring protocol](docs/RESULTS.md) and the [full experiment report](docs/MODEL_REPORT.md).

## Hosted demo

The [Render Blueprint](render.yaml) defines a Free Docker web service. It builds the UI and includes MiniLM so Focused hybrid can run alongside BM25 and the offline answer modes.

For Qwen3 4B inference, [the Oracle setup script](scripts/oracle-qwen.sh) installs the pinned quantized model and serves it through HTTPS. Use an Always Free eligible Ubuntu ARM64 Ampere A1 VM with 2 OCPUs and 12 GB RAM in the tenancy's home region. Point a public DNS hostname at the VM. Allow TCP 80 and 443 in the OCI and host firewalls for Caddy. Limit SSH ingress to the address you administer from.

Run `sudo bash oracle-qwen.sh your-model-hostname` on the VM. In the Render service environment, set `QWEN_MODEL` to `qwen3-4b-q4-k-m`, `QWEN_URL` to the HTTPS origin, and `QWEN_API_KEY` to the contents of the VM's `/etc/passagecheck-qwen/api-key`. Redeploy and verify an answer using **Hosted model** in the browser.

For local Qwen on Windows, start `powershell -NoProfile -File scripts/local-model.ps1 -Backend Cpu -Model qwen3-4b -Port 8081`. In another terminal, run `python -m raglab.browser --local-model qwen3-4b-q4-k-m --local-port 8081 --direct-prompt`. See the [accuracy reproduction commands](docs/MODEL_REPORT.md#accuracy-target).

## Repository layout

| Directory | Contents |
| --- | --- |
| `src/raglab/` | Python retrieval, answer generation, evaluation, and browser assets |
| `data/` | Pinned corpus, manifests, evidence labels, and benchmark questions |
| `results/` | Saved runs, scored annotations, and CSV summary |
| `docs/` | Submission results, failure analysis, and experiment notes |
| `scripts/` | Evaluation and model runtime scripts |
| `tests/` | Retrieval, scoring, generation, and browser tests |

The pinned FastAPI tutorials retain their [source manifest](data/manifest.json) and [MIT license](data/LICENSE.fastapi). [AI use and review provenance](AI_USAGE.md) · [Walkthrough](docs/DEMO.md)
