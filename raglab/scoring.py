"""Aggregate independent review labels and observable abstention outcomes."""

from collections.abc import Iterable, Mapping


def answer_metrics(rows: Iterable[Mapping[str, object]]) -> dict:
    """Return micro claim support and separate rates with explicit denominators."""
    answerable = unanswerable = false_abstentions = false_answers = 0
    scored = correct = supported_claims = total_claims = 0

    for row in rows:
        can_answer, abstained = row.get("answerable"), row.get("abstained")
        if type(can_answer) is not bool or type(abstained) is not bool:
            raise ValueError("Every scored answer needs boolean answerable and abstained fields.")
        answerable += can_answer
        unanswerable += not can_answer
        false_abstentions += can_answer and abstained
        false_answers += not can_answer and not abstained

        label = row.get("correct")
        if label is not None:
            if type(label) is not bool:
                raise ValueError("A correctness review must be true, false, or empty.")
            scored += 1
            correct += label

        supported, total = _claim_counts(row, abstained)
        supported_claims += supported
        total_claims += total

    return {
        "faithfulness": supported_claims / total_claims if total_claims else None,
        "correctness": correct / scored if scored else None,
        "false_answer_rate": false_answers / unanswerable if unanswerable else None,
        "false_abstention_rate": false_abstentions / answerable if answerable else None,
        "counts": {
            "answerable": answerable,
            "unanswerable": unanswerable,
            "false_answers": false_answers,
            "false_abstentions": false_abstentions,
            "scored_correctness": scored,
            "correct_answers": correct,
            "supported_claims": supported_claims,
            "reviewed_claims": total_claims,
        },
    }


def _claim_counts(row: Mapping[str, object], abstained: bool) -> tuple[int, int]:
    supported, total = row.get("supported_claims"), row.get("total_claims")
    if supported is None and total is None:
        return 0, 0
    if type(supported) is not int or type(total) is not int or not 0 <= supported <= total:
        raise ValueError("Claim counts must be paired integers with 0 <= supported <= total.")
    if abstained and total:
        raise ValueError("Abstentions have no factual claims to review.")
    return supported, total
