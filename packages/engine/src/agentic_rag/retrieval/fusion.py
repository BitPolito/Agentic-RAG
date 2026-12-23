"""Fusion of dense and lexical results into one ranking."""

from collections.abc import Sequence

from agentic_rag.config import RetrievalConfig
from agentic_rag.types import Chunk, ScoredChunk


def fuse(
    dense: Sequence[ScoredChunk], lexical: Sequence[ScoredChunk], config: RetrievalConfig
) -> list[ScoredChunk]:
    """Merge two result lists, best first, and return the best `retrieve_k` chunks.

    The result depends only on the arguments: equal scores keep the order of the input, dense
    results first. An empty side leaves the order of the other unchanged.
    """
    if config.fusion == "rrf":
        parts = [
            (hit.chunk, 1 / (config.rrf_k + rank))
            for hits in (dense, lexical)
            for rank, hit in enumerate(hits, start=1)
        ]
    else:
        # Lexical scores have no fixed scale, so the best one becomes 1.
        top = max((hit.score for hit in lexical), default=1.0)
        parts = [(hit.chunk, config.dense_weight * max(hit.score, 0.0)) for hit in dense]
        parts += [(hit.chunk, config.lexical_weight * hit.score / top) for hit in lexical]

    chunks: dict[str, Chunk] = {}
    scores: dict[str, float] = {}
    for chunk, score in parts:
        chunks.setdefault(chunk.id, chunk)
        scores[chunk.id] = scores.get(chunk.id, 0.0) + score
    fused = [ScoredChunk(chunks[chunk_id], score) for chunk_id, score in scores.items()]
    return sorted(fused, key=lambda hit: hit.score, reverse=True)[: config.retrieve_k]
