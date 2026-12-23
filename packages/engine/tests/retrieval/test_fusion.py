from typing import Any

import pytest
from agentic_rag.config import RetrievalConfig
from agentic_rag.retrieval.fusion import fuse
from agentic_rag.testing.conformance import make_chunk
from agentic_rag.types import ScoredChunk

WEIGHTED = RetrievalConfig()
RRF = RetrievalConfig(fusion="rrf")


def hits(**scores: float) -> list[ScoredChunk]:
    return [ScoredChunk(make_chunk(name), score) for name, score in scores.items()]


def ranking(fused: list[ScoredChunk]) -> list[tuple[str, Any]]:
    return [(hit.chunk.id, pytest.approx(hit.score)) for hit in fused]


def test_weighted_fusion_is_the_default() -> None:
    # 0.6 x cosine + 0.4 x lexical score divided by the best one.
    fused = fuse(hits(a=0.9, b=0.5), hits(b=8.0, c=4.0), WEIGHTED)
    assert ranking(fused) == [("b", 0.7), ("a", 0.54), ("c", 0.2)]


def test_rrf_looks_only_at_the_ranks() -> None:
    fused = fuse(hits(a=0.9, b=0.5), hits(b=8.0, c=4.0), RRF)
    assert ranking(fused) == [("b", 1 / 62 + 1 / 61), ("a", 1 / 61), ("c", 1 / 62)]


def test_settings_are_applied() -> None:
    dense, lexical = hits(a=1.0), hits(b=3.0)
    weighted = RetrievalConfig(dense_weight=0.3, lexical_weight=0.7)
    assert ranking(fuse(dense, lexical, weighted)) == [("b", 0.7), ("a", 0.3)]
    rrf = RetrievalConfig(fusion="rrf", rrf_k=1)
    assert ranking(fuse(dense, hits(b=3.0, a=1.0), rrf)) == [("a", 1 / 2 + 1 / 3), ("b", 1 / 2)]


@pytest.mark.parametrize(
    ("config", "dense_only", "lexical_only"),
    [
        (WEIGHTED, [0.54, 0.3], [0.4, 0.2]),
        (RRF, [1 / 61, 1 / 62], [1 / 61, 1 / 62]),
    ],
    ids=["weighted", "rrf"],
)
def test_an_empty_side_keeps_the_order_of_the_other(
    config: RetrievalConfig, dense_only: list[float], lexical_only: list[float]
) -> None:
    b, a = dense_only
    assert ranking(fuse(hits(b=0.9, a=0.5), [], config)) == [("b", b), ("a", a)]
    b, a = lexical_only
    assert ranking(fuse([], hits(b=8.0, a=4.0), config)) == [("b", b), ("a", a)]
    assert fuse([], [], config) == []


@pytest.mark.parametrize("config", [WEIGHTED, RRF], ids=["weighted", "rrf"])
def test_ties_go_to_the_dense_side_and_then_to_the_better_rank(config: RetrievalConfig) -> None:
    # With equal weights z and l tie, then y and a.
    config = config.model_copy(update={"dense_weight": 0.5, "lexical_weight": 0.5})
    fused = fuse(hits(z=1.0, y=0.5), hits(l=6.0, a=3.0), config)
    assert [hit.chunk.id for hit in fused] == ["z", "l", "y", "a"]


def test_equal_scores_on_one_side_keep_its_order() -> None:
    fused = fuse(hits(z=0.5, a=0.5, m=0.5), [], WEIGHTED)
    assert [hit.chunk.id for hit in fused] == ["z", "a", "m"]


def test_a_negative_similarity_counts_as_none() -> None:
    # Otherwise c would lose to b because the dense search found it.
    fused = fuse(hits(a=0.9, c=-0.5), hits(c=4.0, b=2.0), WEIGHTED)
    assert ranking(fused) == [("a", 0.54), ("c", 0.4), ("b", 0.2)]


@pytest.mark.parametrize("config", [WEIGHTED, RRF], ids=["weighted", "rrf"])
def test_only_the_best_candidates_are_kept(config: RetrievalConfig) -> None:
    config = config.model_copy(update={"retrieve_k": 2})
    fused = fuse(hits(a=0.9, b=0.5), hits(b=8.0, c=4.0), config)
    assert [hit.chunk.id for hit in fused] == ["b", "a"]
