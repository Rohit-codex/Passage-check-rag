import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from raglab.core import Chunk
from raglab.local_model import LocalModelAnswerer


QUESTION = "Can I provide a default value?"
SOURCE = "The query parameter accepts a default value."
CHUNKS = [Chunk("query", 0, len(SOURCE), SOURCE)]
CLAIM = {"text": SOURCE, "citations": [1]}


def reply(claims, finish_reason="stop"):
    return {
        "choices": [{
            "finish_reason": finish_reason,
            "message": {"content": json.dumps({"claims": claims})},
        }],
    }


class LocalModelAnswererTests(unittest.TestCase):
    def test_direct_prompt_keeps_original_ranks_and_cleans_document_markup(self):
        text = 'Use <a href="https://example.com">`Thing`</a> here. {* ../../example.py hl[9] *}'
        chunks = [Chunk("docs", 0, len(text), text)]
        payload = LocalModelAnswerer("fixture", direct_prompt=True)._payload(QUESTION, chunks)
        passage, = json.loads(payload["messages"][1]["content"])["passages"]
        self.assertEqual(passage, {"rank": 1, "document": "docs", "text": "Use `Thing` here."})
        self.assertIn("every part", payload["messages"][0]["content"])

    def test_sends_hosted_requests_over_https_with_a_bearer_key(self):
        with patch("raglab.local_model.HTTPSConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(reply([CLAIM])).encode()
            answerer = LocalModelAnswerer("fixture", url="https://inference.example.com:8443", api_key="fixture-key")
            self.assertEqual(answerer.answer(QUESTION, CHUNKS)["claims"], [CLAIM])
            self.assertEqual(connection.call_args.args, ("inference.example.com", 8443))
            request = connection.return_value.request.call_args
            self.assertEqual(request.args, ("POST", "/v1/chat/completions"))
            self.assertEqual(request.kwargs["headers"]["Authorization"], "Bearer fixture-key")

    def test_hosted_model_requires_an_https_origin_and_a_key(self):
        for url, key in [("http://inference.example.com", "fixture-key"),
                         ("https://inference.example.com", ""),
                         ("https://inference.example.com/another-path", "fixture-key")]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                LocalModelAnswerer("fixture", url=url, api_key=key)

    def test_direct_mode_treats_an_explicit_missing_evidence_message_as_abstention(self):
        refusal = {"text": "The requested flag is not mentioned in the provided passages.", "citations": [1]}
        backend = LocalModelAnswerer("fixture", direct_prompt=True)
        with patch.object(backend, "_request", return_value=reply([refusal, CLAIM])):
            self.assertTrue(backend.answer("Which flag limits concurrency?", CHUNKS)["abstained"])

    def test_direct_mode_preserves_an_answer_about_missing_function_arguments(self):
        claim = {"text": "If a default is not provided, the query parameter is required.", "citations": [1]}
        backend = LocalModelAnswerer("fixture", direct_prompt=True)
        with patch.object(backend, "_request", return_value=reply([claim])):
            self.assertEqual(backend.answer(QUESTION, CHUNKS)["claims"], [claim])

    def test_sends_schema_constrained_request_to_loopback_and_returns_citations(self):
        with patch("raglab.local_model.HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(reply([CLAIM])).encode("utf-8")
            answer = LocalModelAnswerer("fixture", port=8123).answer(QUESTION, CHUNKS)

            self.assertEqual(connection.call_args.args, ("127.0.0.1", 8123))
            request = connection.return_value.request.call_args
            self.assertEqual(request.args, ("POST", "/v1/chat/completions"))
            payload = json.loads(request.kwargs["body"])
            self.assertEqual(payload["model"], "fixture")
            self.assertEqual(payload["response_format"]["type"], "json_schema")
            claims_schema = payload["response_format"]["schema"]["properties"]["claims"]
            self.assertEqual(claims_schema["maxItems"], 3)
            claim_schema = claims_schema["items"]["properties"]
            self.assertLessEqual(claim_schema["text"]["maxLength"], 320)
            self.assertEqual(claim_schema["citations"]["minItems"], 1)
            self.assertEqual(claim_schema["citations"]["items"]["maximum"], 1)
            self.assertEqual(payload["temperature"], 0)
            self.assertIsInstance(payload["seed"], int)
            user_prompt = json.loads(payload["messages"][1]["content"])
            self.assertEqual(user_prompt["question"], QUESTION)
            self.assertEqual(user_prompt["passages"][0]["rank"], 1)
            self.assertEqual(user_prompt["passages"][0]["text"], SOURCE)
            connection.return_value.close.assert_called_once_with()

        self.assertEqual(answer["claims"], [CLAIM])
        self.assertFalse(answer["abstained"])
        self.assertIn("[1]", answer["answer"])

    def test_abstains_without_requesting_completion_for_empty_context(self):
        answerer = LocalModelAnswerer("fixture")
        with patch.object(answerer, "_request") as request:
            answer = answerer.answer(QUESTION, [])
        request.assert_not_called()
        self.assertTrue(answer["abstained"])
        self.assertEqual(answer["claims"], [])

    def test_empty_claim_list_is_explicit_abstention(self):
        answerer = LocalModelAnswerer("fixture")
        with patch.object(answerer, "_request", return_value=reply([])):
            answer = answerer.answer(QUESTION, CHUNKS)
        self.assertTrue(answer["abstained"])
        self.assertEqual(answer["claims"], [])

    def test_rejects_out_of_range_citations_and_truncated_responses(self):
        answerer = LocalModelAnswerer("fixture")
        invalid_claim = {"text": SOURCE, "citations": [2]}
        invalid_responses = [
            reply([invalid_claim]),
            reply([CLAIM] * 4),
            reply([{"text": "word " * 65, "citations": [1]}]),
            reply([{"text": SOURCE, "citations": [1, 1]}]),
            reply([CLAIM], finish_reason="length"),
            {"choices": []},
        ]
        for response in invalid_responses:
            with self.subTest(response=response), patch.object(
                answerer, "_request", return_value=response
            ):
                with self.assertRaisesRegex(RuntimeError, "complete answer with valid citations"):
                    answerer.answer(QUESTION, CHUNKS)

    def test_reports_http_error_instead_of_abstaining(self):
        with patch("raglab.local_model.HTTPConnection") as connection:
            connection.return_value.getresponse.return_value.status = 503
            with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
                LocalModelAnswerer("fixture").answer(QUESTION, CHUNKS)
        connection.return_value.close.assert_called_once_with()

    def test_reuses_cached_output_and_distinguishes_question_and_model(self):
        with TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir) / "nested"
            first = LocalModelAnswerer("fixture", cache_dir=cache_dir)
            with patch.object(first, "_request", return_value=reply([CLAIM])) as request:
                expected = first.answer(QUESTION, CHUNKS)
                self.assertEqual(first.answer(QUESTION, CHUNKS), expected)
                request.assert_called_once()

            second = LocalModelAnswerer("fixture", cache_dir=cache_dir)
            with patch.object(second, "_request", return_value=reply([])) as request:
                self.assertEqual(second.answer(QUESTION, CHUNKS), expected)
                request.assert_not_called()
                self.assertTrue(second.answer("A different question?", CHUNKS)["abstained"])
                request.assert_called_once()

            another_model = LocalModelAnswerer("another-fixture", cache_dir=cache_dir)
            with patch.object(another_model, "_request", return_value=reply([])) as request:
                self.assertTrue(another_model.answer(QUESTION, CHUNKS)["abstained"])
                request.assert_called_once()

    def test_refreshes_corrupt_cache_with_valid_output(self):
        with TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            answerer = LocalModelAnswerer("fixture", cache_dir=cache_dir)
            with patch.object(answerer, "_request", return_value=reply([CLAIM])):
                expected = answerer.answer(QUESTION, CHUNKS)
            cache_file, = cache_dir.glob("*.json")
            cache_file.write_text("corrupt", encoding="utf-8")

            with patch.object(answerer, "_request", return_value=reply([CLAIM])) as request:
                self.assertEqual(answerer.answer(QUESTION, CHUNKS), expected)
                self.assertEqual(answerer.answer(QUESTION, CHUNKS), expected)
                request.assert_called_once()
            self.assertEqual(list(cache_dir.iterdir()), [cache_file])

    def test_validates_loopback_port_and_required_model(self):
        for port in (0, 65536, True):
            with self.subTest(port=port), self.assertRaisesRegex(ValueError, "port"):
                LocalModelAnswerer("fixture", port=port)
        with self.assertRaisesRegex(ValueError, "model"):
            LocalModelAnswerer(" ")

