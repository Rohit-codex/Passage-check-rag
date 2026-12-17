"""Match common FastAPI questions to reviewed answers in a source-backed BM25 index."""

from dataclasses import dataclass
from collections import Counter
import math
import re

from .answering import _answer
from .core import Chunk, Evidence, gold_spans, normalize, read_jsonl
from .evidence_check import check_answer
from .focused_retrieval import OFFLINE_BOUNDARY
from .lexical_answer import OfflineAnswerer
from .lexical_retrieval import _normalize
from .retrieval import BM25


GUIDE_FILES = tuple(f"offline-guide-{area}.jsonl" for area in ("requests", "responses", "dependencies"))
_FILLER = {"am", "an", "and", "as", "at", "be", "both", "but", "by", "do", "if", "in", "is", "it", "my", "of", "on",
           "or", "so", "that", "to", "api", "code", "example", "help", "really", "exactly", "suppos", "think", "please",
           "want", "make", "instead"}
_SYNONYMS = {"annotation": "type", "annotate": "type", "argument": "parameter", "attribute": "field", "property": "field",
             "dictionary": "dict", "declaration": "declare", "endpoint": "route", "operation": "route", "clas": "class",
             "receiv": "receive", "dash": "hyphen", "nest": "embed", "wrap": "embed",
             "outgo": "response", "returning": "return", "sent": "send", "timing": "time"}
_INTENTS = (
    (re.compile(r"^\s*when\s+(?:is|does|do|will)\b", re.I), re.compile(r"\b(?:after|before|while|during|until|once)\b", re.I)),
    (re.compile(r"\b(?:instantiate|construct|initialize)\b", re.I), re.compile(r"\b(?:instantiate|construct|initialize|create|pass .+ to)\b", re.I)),
    (re.compile(r"\b(?:take priority|takes priority|take precedence|takes precedence|which .+ uses?\b.+\bboth|both.+\bwhich .+ uses?\b)", re.I),
     re.compile(r"\b(?:priority|precedence|wins|takes? effect)\b", re.I)),
)


def _query_terms(text):
    plain = re.sub(r"\bfast\s*api\b", " ", text, flags=re.I)
    normalized = _normalize(plain).split()
    return frozenset(_SYNONYMS.get(term, term) for term in normalized if term not in _FILLER)


@dataclass(frozen=True)
class GuideEntry:
    answer: str
    evidence: tuple[Evidence, ...]
    passages: tuple[Chunk, ...]
    terms: frozenset[str]


def _passage(item, documents):
    start, end = gold_spans(item, documents)[0]
    text = documents[item.doc_id].text
    # Small margins preserve a nearby code identifier or definition without changing offsets.
    left = text.find(" ", max(0, start - 100), start)
    right = text.rfind(" ", end, min(len(text), end + 100))
    start = left + 1 if left >= 0 else start
    end = right if right > end else end
    return Chunk(item.doc_id, start, end, text[start:end])


def load_guide(data_dir, documents, ranker, *, prefer_direct=False):
    rows = [row for name in GUIDE_FILES if (data_dir / name).is_file()
            for row in read_jsonl(data_dir / name)]
    return OfflineGuide(rows, documents, ranker, prefer_direct=prefer_direct)


class OfflineGuide:
    """Retrieve verified answer records first and fall back to literal source excerpts."""

    def __init__(self, rows, documents, ranker, *, prefer_direct=False):
        self.ranker = ranker
        self.fallback = OfflineAnswerer(prefer_direct=prefer_direct)
        self.entries = {}
        self.aliases = {}
        for index, row in enumerate(rows):
            entry = self._entry(row, documents)
            key = str(index)
            self.entries[key] = entry
            questions = (row["question"], *row["aliases"])
            for position, question in enumerate(questions):
                terms = _query_terms(question)
                if not terms:
                    raise ValueError("Guide entries need a searchable question.")
                words = [*sorted(terms), *sorted(terms), *sorted(entry.terms - terms)]
                record = Chunk(key, position, position + 1, " ".join(words))
                self.aliases[record] = terms
        self.index = BM25(tuple(self.aliases))
        frequency = Counter(term for terms in self.aliases.values() for term in terms)
        self.term_weight = {term: math.log1p(len(self.aliases) / (1 + count)) for term, count in frequency.items()}
        self.unknown_weight = max(self.term_weight.values(), default=1.0)

    @staticmethod
    def _entry(row, documents):
        if (not isinstance(row["question"], str) or not isinstance(row["aliases"], list)
                or not all(isinstance(alias, str) for alias in row["aliases"])
                or not isinstance(row["answer"], str) or not row["answer"].strip() or not row["evidence"]):
            raise ValueError("Invalid offline guide entry.")
        evidence = tuple(Evidence(item["doc_id"], normalize(item["quote"])) for item in row["evidence"])
        terms = _query_terms(row["answer"])
        return GuideEntry(row["answer"], evidence, tuple(_passage(item, documents) for item in evidence), terms)

    def _match(self, question):
        terms = _query_terms(question)
        if not terms or not self.aliases:
            return None
        total = self._weight(terms)
        numbers = {term for term in terms if term.isdigit()}
        qualifiers = [constraint for trigger, constraint in _INTENTS if trigger.search(question)]
        threshold = 0.53 if len(terms - self.term_weight.keys()) >= 2 else 0.46
        best, best_score = None, 0.0
        for candidate in self.index.rank(" ".join(sorted(terms)), 20):
            alias = self.aliases[candidate]
            entry = self.entries[candidate.doc_id]
            if any(not pattern.search(entry.answer) for pattern in qualifiers):
                continue
            shared = terms & alias
            additional = (terms & entry.terms) - shared
            if not shared or len(shared | additional) < min(2, len(terms)) or not numbers <= (alias | entry.terms):
                continue
            coverage = (self._weight(shared) + 0.45 * self._weight(additional)) / total
            score = 0.80 * coverage + 0.20 * self._weight(shared) / self._weight(alias)
            if coverage >= threshold and score >= 0.46 and score > best_score:
                best, best_score = entry, score
        return best

    def _weight(self, terms):
        return sum(self.term_weight.get(term, self.unknown_weight) for term in sorted(terms))

    def _parts(self, question):
        parts = OFFLINE_BOUNDARY.split(question, maxsplit=1)
        matches = [(part, self._match(part)) for part in parts]
        if len(parts) > 1 and not any(entry for _, entry in matches):
            return [(question, self._match(question))]
        return matches

    def rank(self, query, k):
        if k <= 0:
            raise ValueError("k must be positive.")
        passages = [chunk for _, entry in self._parts(query) if entry for chunk in entry.passages]
        return list(dict.fromkeys([*passages, *self.ranker.rank(query, k)]))[:k]

    def answer(self, question, chunks):
        claims = []
        for part, entry in self._parts(question):
            citations = self._citations(entry, chunks) if entry else []
            if citations:
                claim = {"text": entry.answer, "citations": citations}
                if not check_answer(_answer([claim]), chunks)["abstained"]:
                    claims.append(claim)
                    continue
            fallback = self.fallback.answer(part, chunks)
            if fallback["abstained"]:
                return _answer([])
            claims.extend(fallback["claims"])
        return _answer([claim for index, claim in enumerate(claims) if claim not in claims[:index]])

    @staticmethod
    def _citations(entry, chunks):
        ranks = []
        for item in entry.evidence:
            rank = next((rank for rank, chunk in enumerate(chunks, 1)
                         if item.doc_id == chunk.doc_id and item.quote in chunk.text), None)
            if rank is None:
                return []
            ranks.append(rank)
        return list(dict.fromkeys(ranks))
