"""Reranker on ONNX models that need no GPU. Needs the `flashrank` extra."""

from collections.abc import Sequence
from pathlib import Path

from flashrank import Ranker, RerankRequest

from agentic_rag.errors import BackendUnavailable
from agentic_rag.types import ScoredChunk


class FlashrankReranker:
    """Scores each candidate with one of the pairwise models of flashrank."""

    def __init__(self, cache_dir: Path, model_name: str = "ms-marco-MiniLM-L-12-v2") -> None:
        """Load the model, downloading it into `cache_dir` the first time.

        Raises:
            BackendUnavailable: If the model cannot be downloaded or loaded.
        """
        try:
            self._ranker = Ranker(model_name, cache_dir=str(cache_dir), log_level="WARNING")
        except Exception as error:
            raise BackendUnavailable(str(error), backend="flashrank") from error

    def rerank(self, query: str, candidates: Sequence[ScoredChunk]) -> list[ScoredChunk]:
        """Return every candidate with the score of the model, best first."""
        if not candidates:
            return []
        passages = [{"id": index, "text": hit.chunk.text} for index, hit in enumerate(candidates)]
        try:
            results = self._ranker.rerank(RerankRequest(query=query, passages=passages))
        except Exception as error:
            raise BackendUnavailable(str(error), backend="flashrank") from error
        return [
            ScoredChunk(candidates[result["id"]].chunk, float(result["score"]))
            for result in results
        ]
