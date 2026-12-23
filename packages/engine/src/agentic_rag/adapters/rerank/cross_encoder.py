"""Reranker on sentence-transformers models. Needs the `cross-encoder` extra."""

from collections.abc import Sequence
from threading import Lock

from sentence_transformers import CrossEncoder
from torch import nn

from agentic_rag.errors import BackendUnavailable
from agentic_rag.types import ScoredChunk


class CrossEncoderReranker:
    """Scores each candidate with a cross-encoder that has one output."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2") -> None:
        """Load the model, downloading it into the Hugging Face cache the first time.

        Raises:
            BackendUnavailable: If the model cannot be downloaded or loaded.
        """
        try:
            # The default model asks for no activation, which gives scores outside [0, 1].
            self._model = CrossEncoder(model_name, activation_fn=nn.Sigmoid())
        except Exception as error:
            raise BackendUnavailable(str(error), backend="cross-encoder") from error
        # Two predictions at the same time crash the process on an Apple GPU.
        self._lock = Lock()

    def rerank(self, query: str, candidates: Sequence[ScoredChunk]) -> list[ScoredChunk]:
        """Return every candidate with the score of the model, best first."""
        if not candidates:
            return []
        try:
            with self._lock:
                scores = self._model.predict([(query, hit.chunk.text) for hit in candidates])
        except Exception as error:
            raise BackendUnavailable(str(error), backend="cross-encoder") from error
        ranked = [
            ScoredChunk(hit.chunk, score)
            for hit, score in zip(candidates, scores.tolist(), strict=True)
        ]
        return sorted(ranked, key=lambda hit: hit.score, reverse=True)
