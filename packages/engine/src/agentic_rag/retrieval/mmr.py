"""Selection of relevant chunks that do not repeat each other."""

import math
from collections.abc import Sequence

from agentic_rag.config import RetrievalConfig
from agentic_rag.ports import Embedder
from agentic_rag.types import ScoredChunk, Vector


def select_diverse(
    hits: Sequence[ScoredChunk], embedder: Embedder, config: RetrievalConfig
) -> list[ScoredChunk]:
    """Pick `top_k` chunks by maximal marginal relevance, in the order they are picked.

    Each pick maximises `mmr_lambda` x score - (1 - `mmr_lambda`) x similarity to the closest
    chunk already picked. With a `mmr_lambda` of 1 only the scores count, and nothing is embedded.

    Args:
        hits: Candidates, best first, with scores in [0, 1] such as those of a `Reranker`.
        embedder: Gives the vectors to compare the candidates with each other.
        config: Provides `top_k` and `mmr_lambda`.
    """
    if config.mmr_lambda == 1:
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[: config.top_k]
    vectors = embedder.embed_passages([hit.chunk.text for hit in hits])
    closest = [0.0] * len(hits)
    remaining = list(range(len(hits)))
    selected: list[ScoredChunk] = []

    def gain(index: int) -> float:
        relevance = config.mmr_lambda * hits[index].score
        return relevance - (1 - config.mmr_lambda) * closest[index]

    while remaining and len(selected) < config.top_k:
        best = max(remaining, key=gain)
        remaining.remove(best)
        selected.append(hits[best])
        for index in remaining:
            closest[index] = max(closest[index], cosine(vectors[best], vectors[index]))
    return selected


def cosine(left: Vector, right: Vector) -> float:
    """Return the cosine similarity of two vectors, 0 if one has only zeros."""
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norms = math.hypot(*left) * math.hypot(*right)
    return dot / norms if norms else 0.0
