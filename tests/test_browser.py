import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from raglab.browser import create_server


PROJECT = Path(__file__).resolve().parents[1]


class BrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        server = create_server(port=0, data_dir=PROJECT / "data", cache_dir=Path(temporary.name))
        cls.addClassCleanup(server.server_close)
        cls.base_url = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join, 5)
        cls.addClassCleanup(server.shutdown)

    def get(self, path):
        return urlopen(f"{self.base_url}{path}", timeout=5)

    def test_serves_browser_interface_and_assets(self):
        with self.get("/") as response:
            self.assertEqual(response.headers.get_content_type(), "text/html")
            page = response.read().decode("utf-8")

        for path, content_type in (
            ("/assets/app.js", {"text/javascript", "application/javascript"}),
            ("/assets/evaluation.js", {"text/javascript", "application/javascript"}),
            ("/assets/style.css", {"text/css"}),
            ("/assets/interface-font.woff2", {"font/woff2"}),
        ):
            with self.subTest(path=path), self.get(path) as response:
                self.assertIn(path, page)
                self.assertIn(response.headers.get_content_type(), content_type)
                self.assertTrue(response.read())

    def test_evaluation_exposes_real_hits_and_reviewed_claim_counts_without_models(self):
        with patch("raglab.browser.Dense") as dense, self.get("/api/evaluation") as response:
            evaluation = json.load(response)
        dense.assert_not_called()

        audit, held_out, capacity = evaluation["retrieval"][:3]
        self.assertEqual((audit["questions"], audit["top_k"]), (12, 5))
        by_retriever = {row["retriever"]: row for row in audit["rows"]}
        self.assertEqual(set(by_retriever), {"bm25", "dense", "hybrid", "contextual", "diverse"})
        self.assertEqual((by_retriever["hybrid"]["hits"], by_retriever["hybrid"]["answerable_count"]), (8, 8))
        self.assertEqual(held_out["questions"], 20)
        self.assertEqual(capacity["questions"], 20)
        topic = next(row for row in capacity["rows"] if row["retriever"] == "topic")
        self.assertEqual((topic["hits"], topic["answerable_count"]), (15, 17))
        self.assertTrue(all(row["counts"]["scored_correctness"] == 20
                            for row in evaluation["capacity_faithfulness"]["rows"]))
        offline = next(report for report in evaluation["retrieval"] if report["id"] == "offline-guide-retrieval")
        self.assertEqual(offline["questions"], 20)
        guide = next(row for row in evaluation["offline_guide_faithfulness"]["rows"] if row["generator"] == "guide")
        self.assertEqual(guide["counts"]["correct_answers"], 14)

        reviews = {(row["generator"], row["retriever"]): row for row in evaluation["faithfulness"]["rows"]}
        self.assertEqual(set(reviews), {("extractive", "bm25"), ("extractive", "dense"), ("local", "bm25")})
        counts = reviews["local", "bm25"]["counts"]
        self.assertEqual((counts["supported_claims"], counts["reviewed_claims"]), (9, 22))

    def test_offline_guide_can_answer_and_cite_without_a_model(self):
        query = urlencode({"q": "What is the default ReDoc route?", "retriever": "guide", "generator": "guide"})
        with patch("raglab.browser.Dense") as dense, self.get(f"/api/ask?{query}") as response:
            result = json.load(response)
        dense.assert_not_called()
        self.assertIn("/redoc", result["answer"])
        self.assertTrue(result["claims"][0]["citations"])

    def test_ask_returns_answer_and_its_retrieved_sources(self):
        query = urlencode({"q": "How do I make a query parameter optional with a default value?", "retriever": "bm25"})

        with self.get(f"/api/ask?{query}") as response:
            self.assertEqual(response.headers.get_content_type(), "application/json")
            result = json.load(response)

        self.assertFalse(result["abstained"])
        self.assertEqual(result["generator"], "extractive")
        self.assertTrue(result["answer"])
        self.assertTrue(result["claims"])
        sources = {chunk["rank"]: chunk for chunk in result["chunks"]}
        for claim in result["claims"]:
            for rank in claim["citations"]:
                with self.subTest(rank=rank):
                    self.assertIn(claim["text"], sources[rank]["text"])

    def test_serves_ui_bundles_locally_and_handles_a_python_only_install(self):
        with TemporaryDirectory() as folder:
            for name, setting in (("motion", "MOTION_BUNDLE"), ("guide", "GUIDE_BUNDLE")):
                filename = f"{name}.js"
                bundle = Path(folder) / filename
                with self.subTest(name=name), patch(f"raglab.browser.{setting}", bundle):
                    with self.get(f"/assets/{filename}") as response:
                        self.assertEqual(response.read(), b"")
                    bundle.write_bytes(b"/* test bundle */")
                    with self.get(f"/assets/{filename}") as response:
                        self.assertEqual(response.headers.get_content_type(), "text/javascript")
                        self.assertEqual(response.read(), b"/* test bundle */")

    def test_fastapi_introduction_example_answers_from_the_overview(self):
        for question in ("What is FastAPI?", "What exactly is Fast API?"):
            query = urlencode({"q": question, "retriever": "bm25"})
            with self.subTest(question=question), self.get(f"/api/ask?{query}") as response:
                result = json.load(response)
                self.assertIn("Python web framework", result["answer"])
                sources = {chunk["rank"]: chunk["doc_id"] for chunk in result["chunks"]}
                self.assertIn("fastapi-overview", [sources[rank] for rank in result["claims"][0]["citations"]])

    def test_returns_bad_request_for_empty_question_or_unsupported_retriever(self):
        for parameters in (
            {"q": "  ", "retriever": "bm25"},
            {"q": "How do I validate a request?", "retriever": "unknown"},
            {"q": "How do I validate a request?", "generator": "unknown"},
        ):
            with self.subTest(parameters=parameters), self.assertRaises(HTTPError) as caught:
                self.get(f"/api/ask?{urlencode(parameters)}")
            with caught.exception as response:
                self.assertEqual(response.code, 400)

    def test_local_generator_is_hidden_and_unavailable_without_configuration(self):
        with self.get("/api/config") as response:
            self.assertIsNone(json.load(response)["local_model"])

        query = urlencode({"q": "How do I validate a request?", "generator": "local"})
        with self.assertRaises(HTTPError) as caught:
            self.get(f"/api/ask?{query}")
        with caught.exception as response:
            self.assertEqual(response.code, 400)

    def test_returns_not_found_for_unknown_path(self):
        with self.assertRaises(HTTPError) as caught:
            self.get("/unavailable")
        with caught.exception as response:
            self.assertEqual(response.code, 404)

    def test_hybrid_uses_both_retrievers_and_reuses_dense_model(self):
        with patch("raglab.browser.Dense") as dense:
            dense.return_value.rank.return_value = []
            query = urlencode({"q": "How do I validate a request?", "retriever": "hybrid"})
            for _ in range(2):
                with self.get(f"/api/ask?{query}") as response:
                    self.assertTrue(json.load(response)["chunks"])
        dense.assert_called_once()
        self.assertEqual(dense.return_value.rank.call_count, 2)

    def test_evidence_extracts_can_use_topic_retrieval(self):
        query = urlencode({"q": "What is FastAPI?", "retriever": "topic", "generator": "evidence-extractive"})
        with patch("raglab.browser.Dense") as dense:
            dense.return_value.rank.return_value = []
            # Use a separate lab to isolate the lazily cached dense index.
            with create_server(port=0, data_dir=PROJECT / "data") as server:
                thread = Thread(target=server.handle_request, daemon=True)
                thread.start()
                with urlopen(f"http://127.0.0.1:{server.server_port}/api/ask?{query}", timeout=5) as response:
                    result = json.load(response)
                thread.join(5)

        self.assertEqual(result["generator"], "evidence-extractive")
        self.assertIn("Python web framework", result["answer"])
        dense.return_value.rank.assert_called_once()

    def test_focused_retrieval_returns_eight_passages_for_the_answerer(self):
        query = urlencode({"q": "What is FastAPI, and how do I run it?", "retriever": "focused"})
        with patch("raglab.browser.Dense") as dense:
            dense.return_value.rank.return_value = []
            with create_server(port=0, data_dir=PROJECT / "data") as server:
                thread = Thread(target=server.handle_request, daemon=True)
                thread.start()
                with urlopen(f"http://127.0.0.1:{server.server_port}/api/ask?{query}", timeout=5) as response:
                    result = json.load(response)
                thread.join(5)

        self.assertEqual([chunk["rank"] for chunk in result["chunks"]], list(range(1, 9)))
        self.assertEqual(dense.return_value.rank.call_count, 3)


class HostedBrowserTests(unittest.TestCase):
    def test_accepts_the_render_hostname_and_rejects_unconfigured_hosts(self):
        with create_server(port=0, data_dir=PROJECT / "data", public_hostname="passagecheck.onrender.com") as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(thread.join, 5)
            try:
                url = f"http://127.0.0.1:{server.server_port}/api/config"
                with urlopen(Request(url, headers={"Host": "passagecheck.onrender.com"}), timeout=5) as response:
                    self.assertEqual(response.status, 200)
                with self.assertRaises(HTTPError) as error:
                    urlopen(Request(url, headers={"Host": "wrong.example.com"}), timeout=5)
                self.assertEqual(error.exception.code, 400)
            finally:
                server.shutdown()


class LocalBrowserTests(unittest.TestCase):
    def setUp(self):
        answerer_patch = patch("raglab.browser.LocalModelAnswerer")
        self.answerer = answerer_patch.start()
        self.addCleanup(answerer_patch.stop)
        cache = Path("model-cache-for-tests")
        server = create_server(port=0, data_dir=PROJECT / "data", local_model="qwen-test",
                               local_port=8899, generation_cache=cache)
        self.answerer.assert_called_once_with("qwen-test", port=8899, cache_dir=cache)
        self.addCleanup(server.server_close)
        self.base_url = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.shutdown)

    def test_config_and_explicit_local_answer(self):
        with urlopen(f"{self.base_url}/api/config", timeout=5) as response:
            self.assertEqual(json.load(response)["local_model"], "qwen-test")

        generated = {
            "answer": "A properly structured generated answer. [1]",
            "abstained": False,
            "claims": [{"text": "A properly structured generated answer.", "citations": [1]}],
        }
        self.answerer.return_value.answer.return_value = generated
        query = urlencode({"q": "How do I validate a request?", "generator": "local"})
        with urlopen(f"{self.base_url}/api/ask?{query}", timeout=5) as response:
            result = json.load(response)

        self.assertEqual(result["generator"], "local")
        self.assertEqual(result["model"], "qwen-test")
        self.assertEqual(result["claims"], generated["claims"])
        self.assertEqual(self.answerer.return_value.answer.call_args.args[0], "How do I validate a request?")
        self.assertEqual(len(self.answerer.return_value.answer.call_args.args[1]), 5)

    def test_local_model_error_is_visible_without_an_extractive_fallback(self):
        self.answerer.return_value.answer.side_effect = RuntimeError("Model failed")
        query = urlencode({"q": "How do I validate a request?", "generator": "local"})
        with self.assertRaises(HTTPError) as caught:
            urlopen(f"{self.base_url}/api/ask?{query}", timeout=5)
        with caught.exception as response:
            self.assertEqual(response.code, 503)
            body = json.load(response)
        self.assertNotIn("answer", body)
        self.assertIn("local model", body["error"].lower())
