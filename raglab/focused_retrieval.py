"""Balance retrieval across the independently asked parts of a question."""

from itertools import islice, zip_longest
import re


QUESTION_BOUNDARY = re.compile(
    r",?\s+(?:and|also)\s+(?=(?:what|where|when|which|how|why)\b)"
    r"|,\s+(?:and|also)\s+(?=(?:can|does|do|is|are|should|will|would)\b)"
    r"|\?\s+(?=\S)",
    re.IGNORECASE,
)
OFFLINE_BOUNDARY = re.compile(QUESTION_BOUNDARY.pattern + r"|\s+and on the same (?:operation|route|request)\s+", re.I)


class FocusedRetriever:
    """Give both subquestions a result slot while retaining shared-context search."""

    def __init__(self, ranker, *, boundary=QUESTION_BOUNDARY):
        self.ranker = ranker
        self.boundary = boundary

    def rank(self, query, k):
        if k <= 0:
            raise ValueError("k must be positive.")
        parts = self.boundary.split(query, maxsplit=1)
        if k == 1 or len(parts) == 1 or not all(part.strip() for part in parts):
            return self.ranker.rank(query, k)

        depth = max(12, k)
        ranked = [self.ranker.rank(part, depth) for part in (*parts, query)]
        return list(islice(self._interleave(ranked), k))

    @staticmethod
    def _interleave(ranked):
        seen = set()
        for group in zip_longest(*ranked):
            for chunk in group:
                if chunk is not None and chunk not in seen:
                    seen.add(chunk)
                    yield chunk
