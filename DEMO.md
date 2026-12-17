# 60-second demo

[Watch the narrated demo](demo.mp4) or follow the steps below with the saved reports open.

This walkthrough uses saved answers from the held-out benchmark. Both answerers received the same five passages from BM25 for each question. Citation numbers are **passage ranks within that answer**, so open the passage with the corresponding `rank` to check what it says. [Qwen run](results/qwen-paired.json) · [Extractive run](results/held-out.json)

| Time | What to show |
| --- | --- |
| 0–10 s | Introduce the FastAPI Q&A lab and explain that the passage ranking stays fixed while the answerer changes. |
| 10–30 s | Find `test-02` in both reports and use the **BM25** row. Both retrieved the HTTP 204 evidence at rank 1. Qwen answers **HTTP 204 No Content** and cites that passage. The extractive answer cites rank 3 and says only that some responses have no body. |
| 30–50 s | Find `test-18` in the Qwen report. It claims the TestClient default is **10 seconds** and cites rank 2. That passage explains how to use TestClient and does not specify a timeout. This question was labeled unanswerable from the corpus. |
| 50–60 s | On 20 held-out questions, Qwen answered **6/20** correctly versus **4/20** for the extractive answerer, and gave a response on **3/3** unanswerable questions versus **2/3**. Both had the same **10/17 Hit@5**. The answer labels came from Codex-assisted review. |

To recompute the reviewed figures from the saved runs:

```bash
python -m raglab score results/held-out.json results/review-labels.json
python -m raglab score results/qwen-paired.json results/qwen-review-labels.json
```
