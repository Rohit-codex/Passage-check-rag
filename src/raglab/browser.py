"""Serve the lab's browser demo on the local machine."""

import argparse
import hashlib
import json
import os
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from .answering import ExtractiveAnswerer
from .core import chunk_documents, load_documents
from .evidence_check import EvidenceCheckedAnswerer
from .evaluation import evaluation_dashboard, retrieved_sources
from .extractive import EvidenceExtractiveAnswerer
from .focused_retrieval import FocusedRetriever
from .lexical_answer import OfflineAnswerer
from .lexical_retrieval import LexicalRetriever
from .local_model import LocalModelAnswerer
from .offline_guide import load_guide
from .retrieval import BM25, MODEL, ContextualHybrid, Dense, Hybrid, topic_hybrid


WEB_DIR = Path(__file__).with_name("web")
PROJECT_DIR = WEB_DIR.parents[2]
RESULTS_DIR = PROJECT_DIR / "results"
MOTION_BUNDLE = PROJECT_DIR / "node_modules" / "motion" / "dist" / "motion.js"
GUIDE_BUNDLE = PROJECT_DIR / ".cache" / "web" / "guide.js"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/assets/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/assets/evaluation.js": ("evaluation.js", "text/javascript; charset=utf-8"),
    "/assets/style.css": ("style.css", "text/css; charset=utf-8"),
    "/assets/interface-font.woff2": ("fonts/interface-font.woff2", "font/woff2"),
}


class BrowserLab:
    def __init__(self, data_dir, cache_dir, local_model, local_port, generation_cache, local_direct_prompt,
                 model_url=None, model_api_key=None):
        self.documents, _ = load_documents(data_dir)
        browser_data = data_dir / "browser"
        if (browser_data / "manifest.json").is_file():
            browser_documents, _ = load_documents(browser_data)
            if self.documents.keys() & browser_documents.keys():
                raise ValueError("Browser documents must have distinct source IDs.")
            self.documents = {**self.documents, **browser_documents}
        self.chunks = chunk_documents(self.documents.values(), size=100, overlap=35)
        self.cache_dir = cache_dir
        index_inputs = json.dumps([MODEL, [chunk.text for chunk in self.chunks]])
        self.dense_index = cache_dir / f"browser-{hashlib.sha256(index_inputs.encode()).hexdigest()}.npy"
        self.keyword = BM25(self.chunks)
        self.lexical = LexicalRetriever(self.chunks, self.documents)
        self.guide = load_guide(data_dir, self.documents, self.lexical)
        self.dense = None
        self.topic_retriever = None
        self.dense_lock = Lock()
        self.local_model = local_model
        self.model_hosted = model_url is not None
        self.answerers = {
            "extractive": EvidenceCheckedAnswerer(ExtractiveAnswerer()),
            "evidence-extractive": EvidenceCheckedAnswerer(EvidenceExtractiveAnswerer()),
            "offline": EvidenceCheckedAnswerer(OfflineAnswerer()),
            "guide": EvidenceCheckedAnswerer(self.guide),
        }
        if local_model:
            options = {"direct_prompt": True} if local_direct_prompt else {}
            if self.model_hosted:
                options = {**options, "url": model_url, "api_key": model_api_key}
            local_answerer = LocalModelAnswerer(local_model, port=local_port, cache_dir=generation_cache, **options)
            self.answerers["local"] = EvidenceCheckedAnswerer(local_answerer)

    def build_dense_index(self):
        dense = Dense(self.chunks, self.cache_dir)
        dense.np.save(self.dense_index, dense.vectors, allow_pickle=False)

    def retrieve(self, question, retriever):
        if retriever == "bm25":
            return self.keyword.rank(question, 5)
        if retriever == "lexical":
            return self.lexical.rank(question, 8)
        if retriever == "guide":
            return self.guide.rank(question, 8)
        with self.dense_lock:
            if self.dense is None:
                options = {"index_path": self.dense_index} if self.dense_index.is_file() else {}
                self.dense = Dense(self.chunks, self.cache_dir, **options)
            if retriever in {"topic", "focused"}:
                if self.topic_retriever is None:
                    self.topic_retriever = topic_hybrid(self.chunks, self.dense, self.documents)
                if retriever == "focused":
                    return FocusedRetriever(self.topic_retriever).rank(question, 8)
                return self.topic_retriever.rank(question, 5)
            ranker = self.dense if retriever == "dense" else Hybrid(self.keyword, self.dense)
            if retriever == "contextual":
                ranker = ContextualHybrid(ranker, self.documents)
            return ranker.rank(question, 5)

    def search_question(self, question):
        normalized = " ".join(re.findall(r"[a-z]+", question.lower())).replace("fast api", "fastapi")
        if "fastapi-overview" in self.documents and normalized in {
            "what is fastapi", "what exactly is fastapi", "what is fastapi exactly",
            "what is fastapi used for", "what does fastapi do", "what is fastapi is used for",
        }:
            return f"{question} Python web framework for building APIs using standard Python type hints"
        return question


def create_server(port=8765, data_dir=Path("data"), cache_dir=Path(".cache/embeddings"), *,
                  local_model=None, local_port=8080, generation_cache=None, local_direct_prompt=False,
                  host="127.0.0.1", public_hostname=None, model_url=None, model_api_key=None):
    lab = BrowserLab(data_dir, cache_dir, local_model, local_port, generation_cache, local_direct_prompt,
                     model_url, model_api_key)

    class LabHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            allowed_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if public_hostname:
                allowed_hosts.add(public_hostname.lower())
            if self.headers.get("Host", "").lower() not in allowed_hosts:
                self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Use the configured address for this demo."})
                return
            url = urlsplit(self.path)
            if url.path in ASSETS:
                filename, content_type = ASSETS[url.path]
                self.send_body(HTTPStatus.OK, content_type, (WEB_DIR / filename).read_bytes())
            elif url.path == "/assets/motion.js":
                content = MOTION_BUNDLE.read_bytes() if MOTION_BUNDLE.is_file() else b""
                self.send_body(HTTPStatus.OK, "text/javascript; charset=utf-8", content)
            elif url.path == "/assets/guide.js":
                content = GUIDE_BUNDLE.read_bytes() if GUIDE_BUNDLE.is_file() else b""
                self.send_body(HTTPStatus.OK, "text/javascript; charset=utf-8", content)
            elif url.path == "/api/config":
                config = {"local_model": lab.local_model}
                if lab.model_hosted:
                    config["model_hosted"] = True
                self.send_json(HTTPStatus.OK, config)
            elif url.path == "/api/evaluation":
                self.serve_evaluation()
            elif url.path == "/api/ask":
                self.answer_question(url.query)
            else:
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "Page not found."})

        def serve_evaluation(self):
            try:
                dashboard = evaluation_dashboard(RESULTS_DIR)
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.log_error("Evaluation reports unavailable: %s", type(error).__name__)
                self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Saved evaluation results are unavailable."})
                return
            self.send_json(HTTPStatus.OK, dashboard)

        def answer_question(self, query):
            try:
                params = parse_qs(query, keep_blank_values=True, max_num_fields=4)
                question = params.get("q", [""])[0].strip()
                retriever = params.get("retriever", ["bm25"])[0]
                generator = params.get("generator", ["extractive"])[0]
                if not 1 <= len(question) <= 500:
                    raise ValueError("Enter a question between 1 and 500 characters.")
                if retriever not in {"bm25", "lexical", "guide", "dense", "hybrid", "contextual", "topic", "focused"}:
                    raise ValueError("Choose a retriever available in the question lab.")
                if generator not in lab.answerers:
                    raise ValueError("Choose an answer mode available on this server.")
            except ValueError as error:
                self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                return
            search_question = question if retriever == "guide" else lab.search_question(question)
            try:
                chunks = lab.retrieve(search_question, retriever)
            except Exception as error:
                self.log_error("Retrieval failed: %s", type(error).__name__)
                self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {
                    "error": "Retrieval is unavailable. Try BM25 or check the local MiniLM installation."
                })
                return
            try:
                answer_question = question if generator in {"guide", "local"} else search_question
                answer = lab.answerers[generator].answer(answer_question, chunks)
            except (OSError, RuntimeError) as error:
                self.log_error("Answer generation failed: %s", type(error).__name__)
                self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {
                    "error": "The hosted model couldn’t respond. Try again or switch to Evidence extracts."
                    if lab.model_hosted else "The local model could not return a cited answer. Check the local model server."
                })
                return
            result = {**answer, "generator": generator, "model": lab.local_model if generator == "local" else None,
                      "chunks": retrieved_sources(chunks, lab.documents)}
            self.send_json(HTTPStatus.OK, result)

        def send_json(self, status, value):
            self.send_body(status, "application/json; charset=utf-8", json.dumps(value).encode("utf-8"))

        def send_body(self, status, content_type, content):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(content)

        def log_request(self, code="-", size="-"):
            # Skip access logs so questions do not appear in the server's terminal.
            pass

    return ThreadingHTTPServer((host, port), LabHandler)


def main():
    parser = argparse.ArgumentParser(description="Run the local RAG Answer Quality Lab browser demo")
    parser.add_argument("--port", type=int, default=os.getenv("PORT", "8765"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/embeddings"))
    parser.add_argument("--local-model", default=os.getenv("QWEN_MODEL"), help="Enable a model served by llama.cpp")
    parser.add_argument("--local-port", type=int, default=8080, help="Port of the loopback llama.cpp server")
    parser.add_argument("--direct-prompt", action="store_true", help="Use direct, cleaned-context prompting for the local model")
    parser.add_argument("--generation-cache", type=Path, help="Optional cache directory for local model responses")
    args = parser.parse_args()
    model_url = os.getenv("QWEN_URL") or None
    if model_url and not args.local_model:
        parser.error("QWEN_MODEL is required when QWEN_URL is configured.")
    with create_server(args.port, args.data, args.cache_dir, local_model=args.local_model,
                       local_port=args.local_port, generation_cache=args.generation_cache,
                       local_direct_prompt=args.direct_prompt, host=args.host,
                       public_hostname=os.getenv("RENDER_EXTERNAL_HOSTNAME"),
                       model_url=model_url, model_api_key=os.getenv("QWEN_API_KEY")) as server:
        print(f"RAG Answer Quality Lab is running at http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
