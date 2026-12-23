"""Embedder and token counter that need no model."""

import zlib
from collections.abc import Sequence

from agentic_rag.errors import ConfigError
from agentic_rag.types import Vector

NGRAM = 3


class WhitespaceTokenCounter:
    """Counts words separated by whitespace."""

    def count(self, text: str) -> int:
        """Return the number of words in the text."""
        return len(text.split())


class HashEmbedder:
    """Counts hashed character trigrams, so texts that share words get close vectors."""

    def __init__(self, dimension: int = 256, max_tokens: int = 512) -> None:
        """Set the vector length and the longest accepted text, in words."""
        if dimension < 1 or max_tokens < 1:
            raise ConfigError("dimension and max_tokens must be positive", backend="memory")
        self._dimension = dimension
        self._max_tokens = max_tokens
        self._counter = WhitespaceTokenCounter()

    @property
    def dimension(self) -> int:
        """Return the length of every vector."""
        return self._dimension

    @property
    def max_tokens(self) -> int:
        """Return the longest accepted text, in words."""
        return self._max_tokens

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        """Embed each text, in order."""
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> Vector:
        """Embed one text."""
        if self._counter.count(text) > self._max_tokens:
            raise ValueError(f"text is longer than {self._max_tokens} tokens")
        vector = [0.0] * self._dimension
        padded = f" {text.lower()} "
        for start in range(len(padded) - NGRAM + 1):
            gram = padded[start : start + NGRAM]
            # hash() changes from one process to the next.
            vector[zlib.crc32(gram.encode()) % self._dimension] += 1.0
        return vector
