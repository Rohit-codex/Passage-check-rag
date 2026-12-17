# AI tool use

OpenAI Codex helped scope and implement the lab. It selected and fetched the FastAPI corpus, drafted the questions and gold evidence labels, checked that the evidence exists in the pinned files, wrote the Python code and tests, ran the comparison, drafted the documentation, and produced the exploratory answer annotations. The applicant requested the lab and approved the evaluation-first scope. Independent applicant review of the dataset, annotations, and conclusions has yet to take place.

The measured baseline uses the MiniLM embedding model through FastEmbed for dense retrieval and a local extractive procedure to select cited text. Gemini is an optional generation backend. No live Gemini output was used in the checked-in evaluation or answer labels. The report retains the outputs and ranked evidence needed for another reviewer to verify the findings.

In the second iteration, Codex added and tested reciprocal-rank fusion and the local Qwen generator. The local model produced the generated answers through llama.cpp. Codex cannot count its own review as independent applicant annotation. The original extractive report and its labels remain available for comparison.

Codex assembled the one-minute demo from the saved benchmark rows and wrote its narration. The video uses synthetic Windows speech.

Codex authored the 12-question pipeline audit and added the expanded-context retriever and shared citation check. It verified the gold excerpts against the pinned corpus and ran the retrieval comparison and check replay. The audit has yet to receive independent applicant review.

For the capacity benchmark, Codex drafted and froze a separate 20-question set, verified its gold excerpts against the pinned corpus, implemented the topic-aware retriever and Evidence extracts mode, and labeled the saved offline and local-model answers. The review has yet to receive independent applicant verification.

For the accuracy target, one Codex agent authored and verified the frozen question set while other agents developed the retrieval changes using the original tuning split. Codex configured the local Qwen3 run and reviewed the saved answers. The held-out review is Codex-assisted and has yet to receive independent applicant verification.

For the offline configurations, Codex authored source-backed guide records from the pinned tutorials and separately authored the benchmark questions without sharing them with the guide authors. Codex implemented the lexical retriever, question matcher, and excerpt fallback, then reviewed the saved runs. An independent human review is pending.
