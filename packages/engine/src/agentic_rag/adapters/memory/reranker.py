"""Reranker that trusts the incoming order."""

from collections.abc import Sequence

from agentic_rag.types import ScoredChunk


class PassthroughReranker:
    """Keeps the order of the candidates and scores them by rank."""

    def rerank(self, query: str, candidates: Sequence[ScoredChunk]) -> list[ScoredChunk]:
        """Return the candidates as they are, scored 1, 1/2, 1/3 and so on."""
        return [ScoredChunk(hit.chunk, 1 / rank) for rank, hit in enumerate(candidates, start=1)]
