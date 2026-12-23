"""Port for rerankers."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from agentic_rag.types import ScoredChunk


@runtime_checkable
class Reranker(Protocol):
    """Scores candidates against the query."""

    def rerank(self, query: str, candidates: Sequence[ScoredChunk]) -> list[ScoredChunk]:
        """Return every candidate with a new score in [0, 1], best first."""
