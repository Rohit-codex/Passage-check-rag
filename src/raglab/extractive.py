"""Select focused, verbatim evidence without a generation model."""

from collections import Counter
from collections.abc import Sequence
import math
import re

from .answering import Answer, Claim, _answer, _terms
from .core import Chunk
from .evidence_check import UNITS, numeric_details


BOUNDARY = re.compile(r"(?<=[.!?])\s+|\s+(?=#{1,6} |///|\*\s|```)|\s*\{\*.*?\*\}\s*", re.S)
PART = re.compile(r",?\s+and\s+(?=(?:how|what|where|when|which|why)\b)", re.I)
QUANTITY = re.compile(r"\b(?:how (?:many|much|long)|(?:exact|what) (?:number|value|quantity|limit))\b", re.I)
MEASUREMENT = re.compile(r"\b(?:in|how many) ([a-z]+\b|%)", re.I)
HTML = re.compile(r"<[^>]*>")
LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
LOW_VALUE = {"api", "exact", "fastapi", "setting", "value"}
IDENTIFIER = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", re.I)
INCOMPLETE = re.compile(r"\b(?:and|or|with|by|a|the|to)\s*$", re.I)
ALIASES = {
    "application": "app", "argument": "parameter", "before": "first", "dashes": "hyphen",
    "instantiate": "create", "annotation": "type", "receive": "read", "reads": "read",
}


def _match_terms(text: str) -> set[str]:
    terms = {term.removesuffix("s") if len(term) > 4 and term.endswith("s") else term for term in _terms(text)}
    return {ALIASES.get(term, term) for term in terms}


def _fragments(text: str):
    for piece in BOUNDARY.split(text):
        fragment = piece.strip()
        if (len(fragment.split()) > 70 or fragment.endswith("?")
                or INCOMPLETE.search(fragment) or fragment.count("style=") > 1):
            continue
        # Delimiters without prose, code blocks, and snippet references are weak quotes.
        if re.match(r"(?:///$|```|\{\*)", fragment):
            continue
        clean = LINK.sub(r"\1", HTML.sub(" ", fragment))
        if len(_match_terms(clean)) >= 3:
            yield fragment, clean


def _requested_unit(question: str):
    return next((UNITS[word] for match in MEASUREMENT.finditer(question)
                 if (word := match[1].lower()) in UNITS), None)


class EvidenceExtractiveAnswerer:
    """Match separate question parts against precise excerpts with rank citations."""

    def answer(self, question: str, chunks: Sequence[Chunk]) -> Answer:
        chunk_terms = [_match_terms(chunk.text) for chunk in chunks]
        frequency = Counter(term for terms in chunk_terms for term in terms)
        candidates = [(rank, fragment, clean, _match_terms(clean))
                      for rank, chunk in enumerate(chunks, start=1)
                      for fragment, clean in _fragments(chunk.text)]
        claims = []
        for part in PART.split(question, maxsplit=1):
            claim = self._best_claim(part, candidates, frequency, len(chunks))
            if claim is None:
                return _answer([])
            if claim not in claims:
                claims.append(claim)
        return _answer(claims)

    def _best_claim(self, part, candidates, frequency, chunk_count) -> Claim | None:
        query = _match_terms(part)
        if not query:
            return None
        weights = {term: (0.35 if term in LOW_VALUE else 1.0)
                   * (1 + math.log((1 + chunk_count) / (1 + frequency[term])) if frequency[term] else 1)
                   for term in sorted(query)}
        maximum = sum(weights.values())
        unit = _requested_unit(part)
        numeric = bool(unit or QUANTITY.search(part))
        identifiers = {name.lower() for name in IDENTIFIER.findall(part)}
        best = None
        best_score = 0.0
        for rank, fragment, clean, terms in candidates:
            overlap = query & terms
            if len(overlap) < min(2, len(query)):
                continue
            if identifiers and not identifiers.intersection(name.lower() for name in IDENTIFIER.findall(clean)):
                continue
            if numeric and not any(unit is None or actual_unit == unit for _, actual_unit in numeric_details(clean)):
                continue
            coverage = sum(weights[term] for term in sorted(overlap)) / maximum
            if coverage < 0.34:
                continue
            markup = fragment.startswith(("#", "///"))
            score = coverage + 0.15 * len(overlap) / len(terms) + 0.08 / rank - 0.08 * markup
            if score > best_score:
                best_score = score
                best = {"text": fragment, "citations": [rank]}
        return best
