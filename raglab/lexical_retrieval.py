"""Dependency-free BM25 over normalized passages and document topic labels."""

from dataclasses import replace
import re

from .answering import QUESTION_STOP_WORDS
from .focused_retrieval import OFFLINE_BOUNDARY, FocusedRetriever
from .retrieval import BM25, ContextualHybrid, tokenize


MARKUP = re.compile(r"\{\*.*?\*\}|<[^>]+>")
CAMEL_CASE = re.compile(r"([a-z])([A-Z])")
STOP_WORDS = QUESTION_STOP_WORDS | {"fastapi"}


def _stem(word):
    if len(word) > 5 and word.endswith("ies"):
        return word[:-3] + "y"
    for ending in ("ing", "ed", "es", "s"):
        if len(word) >= 4 + len(ending) and word.endswith(ending):
            return word[:-len(ending)]
    return word


def _normalize(text):
    plain_text = CAMEL_CASE.sub(r"\1 \2", MARKUP.sub(" ", text))
    return " ".join(_stem(term) for term in tokenize(plain_text)
                    if (len(term) >= 2 or term.isdigit()) and term not in STOP_WORDS)


class _NormalizedBM25:
    def __init__(self, chunks):
        self.sources = {}
        for chunk in chunks:
            title = _normalize(chunk.doc_id)
            body = " ".join([title] * 3 + [_normalize(chunk.text)])
            self.sources[replace(chunk, text=body)] = chunk
        self.keyword = BM25(tuple(self.sources))

    def rank(self, query, k):
        return [self.sources[candidate] for candidate in self.keyword.rank(_normalize(query), k)]


class LexicalRetriever:
    """Search each part of a question with BM25 and expand the original passages."""

    def __init__(self, chunks, documents):
        lexical = FocusedRetriever(_NormalizedBM25(chunks), boundary=OFFLINE_BOUNDARY)
        self.ranker = ContextualHybrid(lexical, documents, context_words=35)

    def rank(self, query, k):
        return self.ranker.rank(query, k)
