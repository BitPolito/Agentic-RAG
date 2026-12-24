from collections.abc import Sequence

import pytest
from agentic_rag.adapters.memory import HashEmbedder
from agentic_rag.config import RetrievalConfig
from agentic_rag.retrieval.mmr import select_diverse
from agentic_rag.testing.conformance import make_chunk
from agentic_rag.types import ScoredChunk, Vector


class TableEmbedder(HashEmbedder):
    """Gives each text the vector written next to it."""

    def __init__(self, **vectors: Vector) -> None:
        super().__init__()
        self.vectors = vectors

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        return [self.vectors[text] for text in texts]


def hits(**scores: float) -> list[ScoredChunk]:
    return [ScoredChunk(make_chunk(name, name), score) for name, score in scores.items()]


def ids(selected: list[ScoredChunk]) -> list[str]:
    return [hit.chunk.id for hit in selected]


# "copy" has the direction of "best" and "near" is at 0.8 from it; "other" is orthogonal.
EMBEDDER = TableEmbedder(
    best=[1.0, 0.0], copy=[5.0, 0.0], near=[4.0, 3.0], other=[0.0, 2.0], against=[-1.0, 0.0]
)
CANDIDATES = hits(best=0.9, copy=0.8, near=0.7, other=0.4)


def test_near_duplicates_give_way_to_other_content() -> None:
    config = RetrievalConfig(top_k=3, mmr_lambda=0.5)
    # Second pick: copy (0.8 - 1) / 2, near (0.7 - 0.8) / 2, other (0.4 - 0) / 2.
    # Third pick: copy stays at -0.1, near stays at -0.05.
    selected = select_diverse(CANDIDATES, EMBEDDER, config)
    assert selected == [CANDIDATES[0], CANDIDATES[3], CANDIDATES[2]]


def test_the_closest_selected_chunk_sets_the_penalty() -> None:
    config = RetrievalConfig(top_k=4, mmr_lambda=0.5)
    embedder = TableEmbedder(a=[1.0, 0.0], b=[0.0, 1.0], c=[1.0, 0.0], d=[3.0, 4.0])
    # After a and b, c is at 1 from a and 0 from b, and d at 0.6 and 0.8. The last or the
    # average similarity would put c first.
    selected = select_diverse(hits(a=0.9, b=0.8, c=0.55, d=0.5), embedder, config)
    assert ids(selected) == ["a", "b", "d", "c"]


def test_full_weight_on_relevance_keeps_the_input_order() -> None:
    candidates = hits(best=0.9, copy=0.8, other=0.4, near=0.4, against=0.4)
    config = RetrievalConfig(top_k=5, mmr_lambda=1)
    assert select_diverse(candidates, EMBEDDER, config) == candidates
    assert (
        select_diverse(candidates, EMBEDDER, RetrievalConfig(top_k=4, mmr_lambda=1))
        == (candidates[:4])
    )


def test_ties_go_to_the_better_rank() -> None:
    config = RetrievalConfig(top_k=2, mmr_lambda=0.5)
    embedder = TableEmbedder(z=[1.0, 0.0], b=[0.0, 1.0], a=[0.0, 1.0])
    assert ids(select_diverse(hits(z=0.5, b=0.5, a=0.5), embedder, config)) == ["z", "b"]


def test_an_opposite_text_is_only_unrelated() -> None:
    # Counting a negative similarity would reward "against" over a more relevant chunk.
    config = RetrievalConfig(top_k=2, mmr_lambda=0.5)
    selected = select_diverse(hits(best=0.9, other=0.5, against=0.4), EMBEDDER, config)
    assert ids(selected) == ["best", "other"]


@pytest.mark.parametrize("top_k", [0, 1, 2, 10])
def test_up_to_top_k_chunks_are_selected(top_k: int) -> None:
    selected = select_diverse(CANDIDATES[:3], EMBEDDER, RetrievalConfig(top_k=top_k))
    assert len(selected) == min(top_k, 3)


def test_no_candidates() -> None:
    assert select_diverse([], EMBEDDER, RetrievalConfig()) == []


def test_a_text_without_a_direction_is_no_duplicate() -> None:
    config = RetrievalConfig(top_k=2, mmr_lambda=0.5)
    embedder = TableEmbedder(a=[1.0, 0.0], blank=[0.0, 0.0], b=[1.0, 0.0])
    assert ids(select_diverse(hits(a=0.9, b=0.8, blank=0.3), embedder, config)) == ["a", "blank"]


def test_no_weight_on_relevance_looks_only_at_the_similarity() -> None:
    config = RetrievalConfig(top_k=2, mmr_lambda=0)
    selected = select_diverse(hits(best=0.9, copy=0.8, near=0.1), EMBEDDER, config)
    assert ids(selected) == ["best", "near"]


def test_without_diversity_the_best_are_picked_and_nothing_is_embedded() -> None:
    config = RetrievalConfig(top_k=2, mmr_lambda=1)
    # The table is empty, so to embed a text is an error.
    selected = select_diverse(hits(low=0.2, best=0.9, same=0.9), TableEmbedder(), config)
    assert ids(selected) == ["best", "same"]
