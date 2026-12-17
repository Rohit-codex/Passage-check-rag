from argparse import Namespace
from pathlib import Path
import unittest
from unittest.mock import patch

from raglab.__main__ import answer_backend, build_rankers


class ModelCliTests(unittest.TestCase):
    def test_local_generator_requires_identifying_the_model(self):
        with self.assertRaisesRegex(ValueError, "LOCAL_MODEL"):
            answer_backend(Namespace(generator="local", local_model=None))

    @patch("raglab.__main__.LocalModelAnswerer")
    def test_local_generator_receives_the_model_endpoint_and_cache(self, factory):
        cache = Path("generated")
        backend = answer_backend(Namespace(generator="local", local_model="qwen", local_port=8081,
                                           generation_cache=cache))
        factory.assert_called_once_with("qwen", port=8081, cache_dir=cache)
        self.assertIs(backend, factory.return_value)

    @patch("raglab.__main__.Hybrid")
    @patch("raglab.__main__.Dense")
    @patch("raglab.__main__.BM25")
    def test_all_rankers_share_the_underlying_indexes(self, keyword, dense, hybrid):
        rankers = build_rankers(("bm25", "dense", "hybrid"), [], Path("models"))
        keyword.assert_called_once_with([])
        dense.assert_called_once_with([], Path("models"))
        hybrid.assert_called_once_with(keyword.return_value, dense.return_value)
        self.assertEqual(tuple(rankers), ("bm25", "dense", "hybrid"))
