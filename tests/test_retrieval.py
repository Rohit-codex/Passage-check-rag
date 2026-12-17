from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from raglab.core import Chunk
from raglab.retrieval import BM25, Dense


class BM25Tests(unittest.TestCase):
    def test_ranks_source_with_matching_query_terms_first(self):
        distractor = Chunk("body", 0, 12, "Request body")
        relevant = Chunk("query", 0, 26, "Optional query parameters.")
        other = Chunk("test", 0, 12, "Test clients")

        ranked = BM25([distractor, relevant, other]).rank("OPTIONAL query", k=1)

        self.assertEqual(ranked, [relevant])

    def test_rejects_nonpositive_k(self):
        with self.assertRaises(ValueError):
            BM25([]).rank("query", k=0)


@unittest.skipUnless(find_spec("numpy"), "NumPy is required for dense retrieval")
class DenseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Initialize real NumPy before temporarily replacing the encoder module.
        import_module("numpy")

    def test_prebuilt_index_skips_embedding_the_documents_at_runtime(self):
        np = import_module("numpy")
        chunks = [Chunk("first", 0, 5, "first"), Chunk("second", 0, 6, "second")]

        class QueryOnlyEncoder:
            def embed(self, texts):
                if texts != ["query"]:
                    raise AssertionError("The prebuilt index should provide corpus vectors.")
                return [[0, 1]]

        fastembed = SimpleNamespace(TextEmbedding=lambda *args, **kwargs: QueryOnlyEncoder())
        with TemporaryDirectory() as temporary, patch.dict(sys.modules, {"fastembed": fastembed}):
            index = Path(temporary) / "index.npy"
            np.save(index, np.eye(2, dtype=np.float32), allow_pickle=False)
            retriever = Dense(chunks, Path(temporary), index_path=index)
            self.assertEqual(retriever.rank("query", 1), [chunks[1]])

    def test_ranks_by_cosine_similarity_instead_of_vector_length(self):
        aligned = Chunk("aligned", 0, 7, "aligned")
        long_vector = Chunk("long", 0, 4, "long")

        class FakeEncoder:
            def embed(self, texts, *, batch_size=256):
                vectors = {"aligned": [1, 0], "long": [10, 2], "question": [1, 0]}
                return (vectors[text] for text in texts)

        fake_fastembed = SimpleNamespace(TextEmbedding=lambda *args, **kwargs: FakeEncoder())
        with patch.dict(sys.modules, {"fastembed": fake_fastembed}):
            retriever = Dense([long_vector, aligned], cache_dir=Path("."))

        self.assertEqual(retriever.rank("question", k=2), [aligned, long_vector])


    def test_encodes_a_corpus_in_batches_that_fit_limited_memory(self):
        chunks = [Chunk(f"chunk-{index}", 0, 4, "text") for index in range(16)]

        class ConstrainedEncoder:
            def embed(self, texts, *, batch_size=256):
                if min(len(texts), batch_size) > 8:
                    raise RuntimeError("Embedding batch exceeds available memory")
                return ([1, 0] for _ in texts)

        fake_fastembed = SimpleNamespace(TextEmbedding=lambda *args, **kwargs: ConstrainedEncoder())
        with patch.dict(sys.modules, {"fastembed": fake_fastembed}):
            retriever = Dense(chunks, cache_dir=Path("."))

        self.assertEqual(retriever.rank("question", k=1), [chunks[0]])
