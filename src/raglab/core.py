"""Source data, chunking and evidence-level retrieval metrics."""

import hashlib
import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    url: str


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Evidence:
    doc_id: str
    quote: str


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    split: str
    type: str
    reference_answer: str | None
    gold: tuple[Evidence, ...]


def normalize(text):
    return " ".join(text.split())


def load_documents(data_dir):
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    documents = {}
    for item in manifest["documents"]:
        path = (data_dir / item["path"]).resolve()
        if not path.is_relative_to(data_dir.resolve()):
            raise ValueError(f"Document path escapes the corpus: {item['path']}")
        raw = path.read_bytes()
        if "sha256" in item and hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != item["sha256"]:
            raise ValueError(f"Document checksum mismatch: {item['id']}")
        lines = raw.decode("utf-8").splitlines()
        text = normalize("\n".join(line for line in lines if not line.lstrip().startswith("--8<--")))
        if item["id"] in documents or not text:
            raise ValueError(f"Duplicate or empty document: {item['id']}")
        documents[item["id"]] = Document(item["id"], text, item["url"])
    if not documents:
        raise ValueError("The corpus is empty.")
    return documents, manifest


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_questions(data_dir, documents, questions_path=None):
    questions = []
    ids = set()
    for item in read_jsonl(questions_path or data_dir / "questions.jsonl"):
        gold = tuple(Evidence(source["doc_id"], normalize(source["quote"])) for source in item["gold"])
        reference = item["reference_answer"]
        if (item["id"] in ids or item["split"] not in {"tune", "test"}
                or not item["question"].strip() or bool(gold) != bool(reference)
                or len(set(gold)) != len(gold)):
            raise ValueError(f"Invalid question or duplicate evidence: {item['id']}")
        for evidence in gold:
            gold_spans(evidence, documents)
        ids.add(item["id"])
        questions.append(Question(item["id"], item["question"], item["split"], item["type"], reference, gold))
    return questions


def chunk_documents(docs, size, overlap):
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than chunk size.")
    chunks = []
    for doc in docs:
        words = list(re.finditer(r"\S+", doc.text))
        for first in range(0, len(words), size - overlap):
            last = min(first + size, len(words))
            start, end = words[first].start(), words[last - 1].end()
            chunks.append(Chunk(doc.id, start, end, doc.text[start:end]))
            if last == len(words):
                break
    return chunks


def gold_spans(evidence, documents):
    doc = documents.get(evidence.doc_id)
    if not evidence.quote or doc is None or evidence.quote not in doc.text:
        raise ValueError(f"Gold quote was not found in {evidence.doc_id}: {evidence.quote!r}")
    return [(match.start(), match.end()) for match in re.finditer(re.escape(evidence.quote), doc.text)]


def retrieval_metrics(ranked_chunks, evidence, documents, k):
    if k <= 0:
        raise ValueError("k must be positive.")
    if not evidence:
        return None
    first_ranks = []
    for source in evidence:
        spans = gold_spans(source, documents)
        rank = next((index for index, chunk in enumerate(ranked_chunks[:k], 1)
                     if chunk.doc_id == source.doc_id
                     and any(chunk.start <= start and end <= chunk.end for start, end in spans)), None)
        if rank is not None:
            first_ranks.append(rank)
    return {
        "hit": int(bool(first_ranks)),
        "recall": len(first_ranks) / len(evidence),
        "all_evidence": int(len(first_ranks) == len(evidence)),
        "mrr": 1 / min(first_ranks) if first_ranks else 0,
    }
