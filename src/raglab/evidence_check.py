"""Screen checkable literals against the passages actually cited by any answerer."""

import re
from decimal import Decimal


CHECK_VERSION = "cited-literals-v1"
WITHHELD = "I couldn't match an exact detail in this answer to its cited passages. The retrieved sources are available to inspect."


class EvidenceCheckedAnswerer:
    def __init__(self, answerer):
        self.answerer = answerer

    def answer(self, question, chunks):
        return check_answer(self.answerer.answer(question, chunks), chunks)

UNITS = {
    "ms": "milliseconds", "millisecond": "milliseconds", "milliseconds": "milliseconds",
    "s": "seconds", "sec": "seconds", "second": "seconds", "seconds": "seconds",
    "min": "minutes", "minute": "minutes", "minutes": "minutes",
    "hr": "hours", "hour": "hours", "hours": "hours",
    "byte": "bytes", "bytes": "bytes", "kb": "kb", "mb": "mb", "gb": "gb",
    "kib": "kib", "mib": "mib", "gib": "gib", "%": "%",
}
UNIT_PATTERN = "|".join(re.escape(unit) for unit in sorted(UNITS, key=len, reverse=True))
NUMBER_PATTERN = r"[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
NUMBERS = re.compile(rf"(?<![\w.])(?P<number>{NUMBER_PATTERN})(?:\s*(?P<unit>{UNIT_PATTERN}))?(?!\w|\.\d)", re.I)
CODE_NAME = re.compile(r"(?<!`)`([a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*)`(?!`)")
IDENTIFIERS = re.compile(r"\b[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*\b")
SNIPPET_DIRECTIVE = re.compile(r"\{\*.*?\*\}", re.S)


def numeric_details(text):
    return {(Decimal(match["number"].replace(",", "").replace("−", "-")),
             UNITS[match["unit"].lower()] if match["unit"] else None)
            for match in NUMBERS.finditer(text)}


def claim_issues(claim, chunks):
    ranks = claim["citations"]
    if not ranks or any(type(rank) is not int or not 1 <= rank <= len(chunks) for rank in ranks):
        return ["invalid citation"], 0

    passages = [SNIPPET_DIRECTIVE.sub(" ", chunks[rank - 1].text) for rank in ranks]
    evidence_numbers = set().union(*(numeric_details(passage) for passage in passages))
    evidence_names = set().union(*(IDENTIFIERS.findall(passage) for passage in passages))
    evidence_names |= {part for qualified in evidence_names for part in qualified.split(".")}
    claim_text = SNIPPET_DIRECTIVE.sub(" ", claim["text"])
    numbers = numeric_details(claim_text)
    names = set(CODE_NAME.findall(claim_text))
    issues = {f"missing cited identifier {name}" for name in names - evidence_names}
    for number, unit in numbers:
        supported = ((number, unit) in evidence_numbers if unit
                     else any(value == number for value, _ in evidence_numbers))
        if not supported:
            issues.add(f"missing cited value {number}{' ' + unit if unit else ''}")
    return sorted(issues), len(numbers) + len(names)


def check_answer(answer, chunks):
    """Withhold an answer when at least one checkable detail lacks literal backing."""
    evaluated = [claim_issues(claim, chunks) for claim in answer["claims"]]
    issues = sorted({issue for claim_issues_found, _ in evaluated for issue in claim_issues_found})
    checked_count = sum(count for _, count in evaluated)
    status = "withheld" if issues else "matched" if checked_count else "unchecked"
    output = {"answer": WITHHELD, "abstained": True, "claims": []} if issues else dict(answer)
    return {**output, "evidence_check": {"version": CHECK_VERSION, "status": status,
                                        "checked_details": checked_count, "issues": issues}}
