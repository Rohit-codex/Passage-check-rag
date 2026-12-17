"""Rank cited source excerpts for offline question answering."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import math
import re

from .answering import Answer, Claim, _answer
from .core import Chunk
from .evidence_check import numeric_details
from .extractive import IDENTIFIER, QUANTITY, _fragments, _match_terms, _requested_unit
from .focused_retrieval import OFFLINE_BOUNDARY


_ACTION = re.compile(
    r"\b(?:uses?|sets?|declares?|defines?|passes?|reads?|stores?|raises?|returns?|receives?|"
    r"requires?|converts?|needs?|includes?|defaults?|inherits?|runs?|takes?|enables?|disables?|"
    r"prevents?|starts?|ends?|filters?|copies?|wins?|appears?|creates?|controls?|chooses?)\b", re.I,
)
_CODE = re.compile(r"(?<!`)`([^`]+)`(?!`)")
_TEMPORAL = re.compile(r"\b(?:after|before|during|once|until|when)\b", re.I)
_CHOICE = re.compile(r"\b(?:instead|otherwise|priority|takes precedence|rather than)\b", re.I)
_POSSIBILITY = re.compile(r"\b(?:can|cannot|can't|could|may|supports?|allows?)\b", re.I)
_QUESTION_END = re.compile(r"[.!]\s+(?=(?:what|where|when|which|how|why|can|does|do|is|are)\b)", re.I)
_ASIDE = re.compile(r"\b(?:for compatibility|for technical details|for more details|learn more|read more)\b", re.I)
_ANAPHORA = re.compile(r"^(?:\*\s*)?(?:this way|with this|in those cases|in this case)\b", re.I)
_CONFIG_CODE = re.compile(r"[A-Z][A-Za-z\d]+(?:\(|$)|\b[a-z][\w.]*_[\w.]+|\b[a-z][\w.]*=", re.ASCII)
_NAME_QUESTION = re.compile(r"\b(?:which|what)\b.{0,45}\b(?:declaration|attribute|argument|method|option|parameter|setting|annotation|type)\b", re.I)
_DIRECT_CUES = (
    (re.compile(r"\b(?:inherit\w*|extends?|built on|based on|subclass|base class)\b", re.I),
     re.compile(r"\b(?:inherits?|extends?|built on|based on|subclass)\b", re.I)),
    (re.compile(r"\b(?:pass(?:ing)?|give|supply)\b.*\b(?:argument|parameter|option)\b", re.I),
     re.compile(r"\b(?:pass|give|supply|set)\b.*\b(?:to|as|paramet\w*|argum\w*)\b", re.I)),
    (re.compile(r"\b(?:which|what)\b.{0,45}\bmethod\b", re.I), re.compile(r"`[.\w]+\([^`]*\)`", re.I)),
)
_GENERIC = frozenset("api app fastapi default value new example setting want use can need make good data type parameter and or but instead relative letting that same all".split())
_ALTERNATES = {
    "dash": "hyphen", "omit": "exclude", "miss": "exclude", "repeat": "duplicate",
    "entry": "item", "entrie": "item", "outgoing": "output", "invalid": "error",
    "syntax": "code", "handler": "function", "placing": "declare", "placement": "declare",
    "returning": "return", "returned": "return", "sending": "send", "declaration": "declare",
    "ran": "run", "running": "run", "turn": "convert", "reject": "error",
    "disabled": "disable", "enabled": "enable", "upload": "file", "trigger": "run",
    "nested": "inside", "container": "key", "register": "declare", "route": "operation",
    "normally": "default", "shared": "common", "annotation": "type", "attribute": "field",
    "dictionary": "dict", "consume": "use", "keeping": "keep", "overriding": "replace",
    "filter": "exclude", "filtering": "exclude", "without": "exclude", "successfully": "succes",
    "wrapped": "inside", "wrap": "inside", "updates": "change", "updat": "change",
    "updated": "change", "update": "change", "stored": "old", "overwritten": "replace",
    "below": "lower", "above": "upper", "fewer": "lower", "more": "upper",
}


def _terms(text):
    return frozenset(_ALTERNATES.get(word, word) for word in _match_terms(text))


@dataclass(frozen=True)
class _Excerpt:
    rank: int
    text: str
    clean: str
    terms: frozenset[str]
    context: frozenset[str]


def _excerpts(chunk, rank, context):
    previous = ""
    previous_end = 0
    for fragment, clean in _fragments(chunk.text):
        start = chunk.text.find(fragment, previous_end)
        end = start + len(fragment)
        text = fragment
        if (_ANAPHORA.match(fragment) and _CODE.search(previous) and start - previous_end <= 4
                and len(previous.split()) <= 40):
            text = chunk.text[previous_end - len(previous):end]
        yield _Excerpt(rank, text, clean, _terms(clean), context)
        previous, previous_end = fragment, end


class OfflineAnswerer:
    """Select direct source statements and abstain when a requested fact lacks backing."""

    def __init__(self, *, prefer_direct=False):
        self.prefer_direct = prefer_direct

    def answer(self, question: str, chunks: Sequence[Chunk]) -> Answer:
        contexts = [_terms(chunk.text) for chunk in chunks]
        frequency = Counter(term for context in contexts for term in context)
        excerpts = [excerpt
                    for rank, (chunk, context) in enumerate(zip(chunks, contexts), 1)
                    for excerpt in _excerpts(chunk, rank, context)]
        claims = []
        for part in OFFLINE_BOUNDARY.split(question, maxsplit=1):
            claim = self._choose(part, excerpts, frequency, len(chunks))
            if claim is None:
                return _answer([])
            if claim not in claims:
                claims.append(claim)
        return _answer(claims)

    def _choose(self, question, excerpts, frequency, chunk_count) -> Claim | None:
        query = _terms(question)
        if not query:
            return None
        unit = _requested_unit(question)
        quantity = bool(unit or QUANTITY.search(question))
        explicit_numbers = {number for number, _ in numeric_details(question)}
        identifiers = {name.lower() for name in IDENTIFIER.findall(question)}
        weights = {term: (0.4 if term in _GENERIC else 1.0)
                   * (1 + math.log((1 + chunk_count) / (1 + frequency[term])) if frequency[term] else 1)
                   for term in sorted(query)}
        total = sum(weights.values())
        focus = _terms(_QUESTION_END.split(question)[-1])
        focus_total = sum(weights[term] for term in sorted(focus)) or total
        allows = re.match(r"^\s*(?:can|does|do|is|are|will|would)\b", question, re.I)
        asks_name = bool(_NAME_QUESTION.search(question))
        cues = [cue for request, cue in _DIRECT_CUES if request.search(question)] if self.prefer_direct else []
        best, best_score = None, -math.inf
        for excerpt in excerpts:
            overlap = query & excerpt.terms
            numbers = numeric_details(excerpt.clean) if quantity or explicit_numbers else set()
            numeric_match = bool(explicit_numbers & {number for number, _ in numbers})
            responds_to_cue = any(cue.search(excerpt.clean) for cue in cues)
            nearby_topic = query & excerpt.context - _GENERIC
            if (len(overlap) < min(2, len(query)) and not (numeric_match or responds_to_cue)
                    or not (overlap - _GENERIC or responds_to_cue and len(nearby_topic) >= 2)):
                continue
            if identifiers and not identifiers.intersection(name.lower() for name in IDENTIFIER.findall(excerpt.clean)):
                continue
            if quantity and not any(unit is None or unit == actual for _, actual in numbers):
                continue
            direct = sum(weights[term] for term in sorted(overlap)) / total
            surrounding = sum(weights[term] for term in sorted(query & excerpt.context)) / total
            focused = sum(weights[term] for term in sorted(focus & overlap)) / focus_total
            if ((max(direct, focused) < 0.25 and not (numeric_match or responds_to_cue))
                    or surrounding < (0.24 if numeric_match else 0.34 if responds_to_cue else 0.40)):
                continue
            literals = _CODE.findall(excerpt.clean)
            code = any(not (_terms(text) <= query) for text in literals)
            has_name = asks_name and any(_CONFIG_CODE.search(text) for text in literals)
            style = bool(_ACTION.search(excerpt.clean))
            markup = excerpt.text.startswith(("#", "///"))
            timing = question.strip().lower().startswith("when ") and bool(_TEMPORAL.search(excerpt.clean))
            choice = bool(query & {"both", "instead", "either"}) and bool(_CHOICE.search(excerpt.clean))
            score = direct + 0.18 * surrounding + 0.12 * code + 0.15 * style - 0.08 * markup
            score += 0.28 * timing + 0.10 * choice + 0.40 * numeric_match + 0.20 * focused + 0.22 * has_name
            score += 0.15 * bool(allows and _POSSIBILITY.search(excerpt.clean))
            score -= 0.17 * bool(_ASIDE.search(excerpt.clean))
            score += 0.08 / excerpt.rank + 0.10 * len(overlap) / len(excerpt.terms)
            score += 0.50 * responds_to_cue
            if score > best_score:
                best_score = score
                best = {"text": excerpt.text, "citations": [excerpt.rank]}
        return best
