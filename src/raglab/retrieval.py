"""BM25 and exact cosine search over the same chunks."""

import math
import re
from collections import Counter
from itertools import islice

from .core import Chunk

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, chunks, *, title_weight=0):
        self.chunks = tuple(chunks)
        self.terms = [Counter(tokenize(chunk.doc_id) * title_weight + tokenize(chunk.text))
                      for chunk in self.chunks]
        self.lengths = [sum(counts.values()) for counts in self.terms]
        self.avg_length = sum(self.lengths) / max(1, len(chunks)) or 1
        frequencies = Counter(term for counts in self.terms for term in counts)
        self.idf = {term: math.log1p((len(chunks) - freq + 0.5) / (freq + 0.5))
                    for term, freq in frequencies.items()}

    def rank(self, query, k):
        if k <= 0:
            raise ValueError("k must be positive.")
        query_terms = set(tokenize(query)) & self.idf.keys()
        # Sort terms to keep floating-point accumulation stable across runs.
        query_terms = sorted(query_terms)
        scores = []
        for counts, length in zip(self.terms, self.lengths):
            normalization = 1.5 * (0.25 + 0.75 * length / self.avg_length)
            scores.append(sum(self.idf[term] * 2.5 * counts[term] / (counts[term] + normalization)
                              for term in query_terms))
        order = sorted(range(len(self.chunks)), key=lambda i: -scores[i])
        return [self.chunks[i] for i in order[:k]]


class Dense:
    def __init__(self, chunks, cache_dir, *, index_path=None):
        try:
            import numpy as np
            from fastembed import TextEmbedding
        except ImportError as error:
            raise ValueError("Dense retrieval requires: python -m pip install -r requirements.txt") from error
        self.np = np
        self.chunks = tuple(chunks)
        self.encoder = TextEmbedding(MODEL, cache_dir=str(cache_dir), threads=2)
        if index_path is not None:
            self.vectors = np.load(index_path, allow_pickle=False)
            if self.vectors.ndim != 2 or len(self.vectors) != len(self.chunks) or self.vectors.dtype != np.float32:
                raise ValueError("The prebuilt embedding index does not match the corpus.")
            return
        # Small embedding batches limit peak memory in the attention layers.
        embeddings = self.encoder.embed([chunk.text for chunk in self.chunks], batch_size=8)
        self.vectors = self._normalize(list(embeddings))

    def _normalize(self, values):
        matrix = self.np.asarray(values, dtype=self.np.float32)
        norms = self.np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / self.np.maximum(norms, 1e-12)

    def rank(self, query, k):
        if k <= 0:
            raise ValueError("k must be positive.")
        query_vector = self._normalize(list(self.encoder.embed([query])))[0]
        scores = self.vectors @ query_vector
        order = self.np.argsort(-scores, kind="stable")[:k]
        return [self.chunks[index] for index in order]


class Hybrid:
    """Fuse lexical and dense ranks without comparing their raw scores."""

    def __init__(self, keyword, dense, *, dense_weight=1, minimum_depth=20):
        self.rankers = (keyword, dense)
        self.weights = (1, dense_weight)
        self.minimum_depth = minimum_depth

    def rank(self, query, k):
        return self.candidates(query, k)[:k]

    def candidates(self, query, k):
        if k <= 0:
            raise ValueError("k must be positive.")
        depth = max(self.minimum_depth, 4 * k)
        rank_constant = 60
        scores = Counter()
        for ranker, weight in zip(self.rankers, self.weights):
            for rank, chunk in enumerate(ranker.rank(query, depth), start=1):
                scores[chunk] += weight / (rank_constant + rank)
        return sorted(
            scores,
            key=lambda chunk: (-scores[chunk], chunk.doc_id, chunk.start, chunk.end, chunk.text),
        )


class DiverseHybrid(Hybrid):
    """Favor distinct source spans while keeping the original fusion as a fallback."""

    def rank(self, query, k):
        selected = []
        deferred = []
        for candidate in self.candidates(query, k):
            if any(spans_overlap(candidate, prior) for prior in selected):
                deferred.append(candidate)
            else:
                selected.append(candidate)
                if len(selected) == k:
                    break
        return (selected + deferred)[:k]


def spans_overlap(first, second):
    if first.doc_id != second.doc_id:
        return False
    intersection = min(first.end, second.end) - max(first.start, second.start)
    shorter = min(first.end - first.start, second.end - second.start)
    return shorter > 0 and intersection / shorter >= 0.3


class ContextualHybrid:
    """Keep hybrid ranks and add bounded neighboring text from the same source."""

    def __init__(self, hybrid, documents, context_words=20):
        if context_words < 1:
            raise ValueError("Context words must be positive.")
        self.hybrid = hybrid
        self.documents = documents
        self.context_words = context_words

    def rank(self, query, k):
        words = re.compile(r"\S+")
        expanded = []
        for chunk in self.hybrid.rank(query, k):
            text = self.documents[chunk.doc_id].text
            before = list(words.finditer(text, 0, chunk.start))[-self.context_words:]
            after = list(islice(words.finditer(text, chunk.end), self.context_words))
            start = before[0].start() if before else chunk.start
            end = after[-1].end() if after else chunk.end
            expanded.append(Chunk(chunk.doc_id, start, end, text[start:end]))
        return expanded


def topic_hybrid(chunks, dense, documents):
    """Fuse title-aware keyword retrieval with MiniLM and expand the winning spans."""
    keyword = BM25(chunks, title_weight=3)
    hybrid = Hybrid(keyword, dense, dense_weight=1.5, minimum_depth=25)
    return ContextualHybrid(hybrid, documents, context_words=35)
