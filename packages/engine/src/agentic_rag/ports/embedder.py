"""Port for embedding models."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from agentic_rag.types import Vector


@runtime_checkable
class Embedder(Protocol):
    """Turns text into vectors. A text longer than max_tokens raises ValueError."""

    @property
    def dimension(self) -> int:
        """Return the length of every vector."""

    @property
    def max_tokens(self) -> int:
        """Return the longest accepted text, in tokens."""

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        """Embed texts to be indexed or compared, one vector per text, in order."""

    def embed_query(self, text: str) -> Vector:
        """Embed one search query."""
