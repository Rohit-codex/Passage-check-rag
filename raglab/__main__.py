"""Run the lab with `python -m raglab`."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .answering import ExtractiveAnswerer, GeminiAnswerer
from .core import chunk_documents, load_documents, load_questions
from .evaluation import evaluate, replay_evidence_check, retrieved_sources, review_template, score_review, summarize
from .evidence_check import CHECK_VERSION, EvidenceCheckedAnswerer
from .extractive import EvidenceExtractiveAnswerer
from .focused_retrieval import FocusedRetriever
from .lexical_answer import OfflineAnswerer
from .lexical_retrieval import LexicalRetriever
from .local_model import LocalModelAnswerer
from .offline_guide import load_guide
from .retrieval import BM25, MODEL, ContextualHybrid, Dense, DiverseHybrid, Hybrid, topic_hybrid


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def add_retrieval_options(parser, question_only=False):
    parser.add_argument("--data", type=Path, default=Path("data"))
    retrievers = ("bm25", "lexical", "guide", "dense", "hybrid", "diverse", "contextual", "topic", "focused")
    parser.add_argument("--retriever", choices=retrievers if question_only else (*retrievers, "both", "offline", "all"),
                        default="bm25")
    parser.add_argument("--chunk-size", type=int, default=100, help="Chunk size in words")
    parser.add_argument("--overlap", type=int, default=35, help="Overlap in words")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/embeddings"))
    parser.add_argument("--generator", choices=("none", "extractive", "evidence-extractive", "offline", "guide", "local", "gemini"),
                        default="extractive" if question_only else "none")
    parser.add_argument("--gemini-model", default=os.environ.get("GEMINI_MODEL"))
    parser.add_argument("--local-model", default=os.environ.get("LOCAL_MODEL"))
    parser.add_argument("--local-port", type=int, default=8080)
    parser.add_argument("--generation-cache", type=Path)
    parser.add_argument("--direct-prompt", action="store_true", help="Use direct, cleaned-context prompting for a local model")
    parser.add_argument("--direct-excerpts", action="store_true", help="Test relationship-aware excerpts with the offline guide")
    parser.add_argument("--evidence-check", action="store_true", help="Withhold answers with unmatched cited details")


def answer_backend(args):
    if args.generator == "extractive":
        return ExtractiveAnswerer()
    if args.generator == "evidence-extractive":
        return EvidenceExtractiveAnswerer()
    if args.generator == "offline":
        return OfflineAnswerer()
    if args.generator == "local":
        if not args.local_model:
            raise ValueError("Set LOCAL_MODEL or pass --local-model for local runs.")
        options = {"direct_prompt": True} if getattr(args, "direct_prompt", False) else {}
        return LocalModelAnswerer(args.local_model, port=args.local_port, cache_dir=args.generation_cache, **options)
    if args.generator == "gemini":
        if not args.gemini_model:
            raise ValueError("Set GEMINI_MODEL or pass --gemini-model for Gemini runs.")
        return GeminiAnswerer(args.gemini_model)
    return None


def build_rankers(names, chunks, cache_dir, documents=None):
    available = {}
    fusion = set(names) & {"hybrid", "diverse", "contextual"}
    if "bm25" in names or fusion:
        available["bm25"] = BM25(chunks)
    if "lexical" in names:
        available["lexical"] = LexicalRetriever(chunks, documents)
    if set(names) & {"dense", "topic", "focused"} or fusion:
        available["dense"] = Dense(chunks, cache_dir)
    if "hybrid" in names or "contextual" in names:
        available["hybrid"] = Hybrid(available["bm25"], available["dense"])
    if "diverse" in names:
        available["diverse"] = DiverseHybrid(available["bm25"], available["dense"])
    if "contextual" in names:
        available["contextual"] = ContextualHybrid(available["hybrid"], documents)
    if set(names) & {"topic", "focused"}:
        available["topic"] = topic_hybrid(chunks, available["dense"], documents)
    if "focused" in names:
        available["focused"] = FocusedRetriever(available["topic"])
    return {name: available[name] for name in names}


def run_retrieval(args):
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive.")
    if args.command == "ask" and not args.question.strip():
        raise ValueError("Pass a nonempty question.")
    if args.direct_prompt and args.generator != "local":
        raise ValueError("--direct-prompt requires --generator local.")
    if args.direct_excerpts and args.generator != "guide":
        raise ValueError("--direct-excerpts requires --generator guide.")
    documents, manifest = load_documents(args.data)
    chunks = chunk_documents(documents.values(), args.chunk_size, args.overlap)
    comparison = {"both": ("bm25", "dense"), "offline": ("bm25", "lexical", "guide"),
                  "all": ("bm25", "lexical", "guide", "dense", "hybrid", "diverse", "contextual", "topic", "focused")}
    names = comparison.get(args.retriever, (args.retriever,))
    rankers = build_rankers(tuple(name for name in names if name != "guide"), chunks, args.cache_dir, documents)
    guide = None
    if "guide" in names or args.generator == "guide":
        lexical = rankers.get("lexical") or LexicalRetriever(chunks, documents)
        guide = load_guide(args.data, documents, lexical, prefer_direct=args.direct_excerpts)
        if "guide" in names:
            rankers = {name: guide if name == "guide" else rankers[name] for name in names}
    answerer = guide if args.generator == "guide" else answer_backend(args)
    if args.evidence_check:
        if answerer is None:
            raise ValueError("--evidence-check requires an answer generator.")
        answerer = EvidenceCheckedAnswerer(answerer)
    if args.command == "ask":
        retrieved = rankers[args.retriever].rank(args.question, args.top_k)
        output = {"question": args.question, "chunks": retrieved_sources(retrieved, documents)}
        if answerer is not None:
            output.update(answerer.answer(args.question, retrieved))
        return output

    dataset = args.questions or args.data / "questions.jsonl"
    questions = [question for question in load_questions(args.data, documents, dataset) if question.split == args.split]
    if not questions:
        raise ValueError(f"No questions in the {args.split} split.")
    rows = evaluate(questions, documents, rankers, answerer, args.top_k)
    settings = {"split": args.split, "retrievers": names, "generator": args.generator,
                "chunk_size": args.chunk_size, "overlap": args.overlap, "top_k": args.top_k,
                "source_commit": manifest.get("source_commit"),
                "questions_file": dataset.as_posix(),
                "questions_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                "dense_model": MODEL if set(names) - {"bm25", "lexical", "guide"} else None,
                "guide_records": len(guide.entries) if guide else None,
                "direct_excerpts": args.direct_excerpts,
                "context_words_per_side": rankers["contextual"].context_words if "contextual" in rankers else 0,
                "topic_context_words_per_side": (
                    rankers["topic"].context_words if "topic" in rankers else
                    rankers["focused"].ranker.context_words if "focused" in rankers else 0),
                "gemini_model": args.gemini_model if args.generator == "gemini" else None,
                "local_model": args.local_model if args.generator == "local" else None,
                "direct_prompt": args.direct_prompt,
                "evidence_check": CHECK_VERSION if args.evidence_check else None,
                "documents": len(documents), "chunks": len(chunks), "questions": len(questions)}
    summary = summarize(rows)
    write_json(args.output, {"settings": settings, "summary": summary, "rows": rows})
    return summary


def main():
    parser = argparse.ArgumentParser(description="Repeatable retrieval and answer-quality experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="Answer a question and show source passages")
    ask.add_argument("question")
    add_retrieval_options(ask, question_only=True)
    benchmark = commands.add_parser("evaluate", help="Compare retrievers on a frozen question split")
    add_retrieval_options(benchmark)
    benchmark.add_argument("--split", choices=("tune", "test"), default="test")
    benchmark.add_argument("--questions", type=Path, help="Use a separate question set with the same JSONL schema")
    benchmark.add_argument("--output", type=Path, default=Path("results/run.json"))
    review = commands.add_parser("review-template", help="Create a manual annotation sheet for a report")
    review.add_argument("report", type=Path)
    review.add_argument("--output", type=Path, required=True)
    score = commands.add_parser("score", help="Summarize an annotation sheet")
    score.add_argument("report", type=Path)
    score.add_argument("labels", type=Path)
    replay = commands.add_parser("check-report", help="Measure the effect of the evidence check on saved answers")
    replay.add_argument("report", type=Path)
    replay.add_argument("--labels", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "review-template":
            write_json(args.output, review_template(args.report))
            return
        if args.command == "score":
            result = score_review(args.report, args.labels)
        elif args.command == "check-report":
            result = replay_evidence_check(args.report, args.labels)
        else:
            result = run_retrieval(args)
        print(json.dumps(result, ensure_ascii=True, indent=2))
    except (ValueError, TypeError, OSError, KeyError, RuntimeError) as error:
        parser.exit(1, f"raglab: {error}\n")


if __name__ == "__main__":
    main()
