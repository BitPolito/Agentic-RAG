"""Values exchanged with the search ports."""

from dataclasses import dataclass
from typing import TypeAlias

from agentic_rag.types.chunk import Chunk

Vector: TypeAlias = list[float]


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk with its score. Higher is better."""

    chunk: Chunk
    score: float
