import random
from collections.abc import Sequence

import pytest
from agentic_rag.adapters.memory import InMemoryParentStore, WhitespaceTokenCounter
from agentic_rag.config import EvidenceConfig
from agentic_rag.evidence.builder import EvidencePackBuilder
from agentic_rag.testing.conformance import make_chunk
from agentic_rag.types import Chunk, CitationAnchor, EvidencePack, ParentChunk, ScoredChunk

NS = "library"
MARKER = 1  # "[ref_1]" is one word for the counter, and so is "---" between two passages.


def child(name: str, words: int = 1, parent: str = "none", doc_id: str = "a.md") -> Chunk:
    """A chunk of so many words, all equal to its name."""
    chunk = make_chunk(name, " ".join([name] * words), namespace=NS, doc_id=doc_id)
    return chunk.model_copy(update={"parent_id": parent})


def anchor(chunk: Chunk) -> CitationAnchor:
    return CitationAnchor(
        doc_id=chunk.doc_id,
        doc_name=f"The {chunk.doc_id} book",
        citation_label=f"p. {chunk.page}",
        page=chunk.page,
        chunk_id=chunk.id,
        kind=chunk.kind,
    )


def build(
    ranked: Sequence[Chunk],
    parents: dict[str, str] | None = None,
    *,
    max_tokens: int = 1000,
    max_evidence: int = 6,
) -> EvidencePack:
    """Build a pack from chunks in rank order, and parents given as id and text."""
    store = InMemoryParentStore()
    records = [
        ParentChunk(id=name, doc_id="a.md", namespace=NS, text=text)
        for name, text in (parents or {}).items()
    ]
    store.replace(NS, "a.md", records)
    builder = EvidencePackBuilder(
        store,
        WhitespaceTokenCounter(),
        anchor,
        EvidenceConfig(max_tokens=max_tokens, max_evidence=max_evidence),
    )
    hits = [ScoredChunk(chunk, 1 / rank) for rank, chunk in enumerate(ranked, start=1)]
    return builder.build(NS, "What is it?", hits, candidates=hits, dense=hits)


def ids(pack: EvidencePack) -> list[str]:
    return [chunk.chunk_id for chunk in pack.chunks]


def test_a_chunk_is_shown_in_the_text_around_it() -> None:
    pack = build([child("c1", parent="p1")], {"p1": "before c1 after"})
    assert pack.deduped_passages == ["before c1 after"]
    (chunk,) = pack.chunks
    # The citation stays on the chunk that matched.
    assert (chunk.chunk_id, chunk.text) == ("c1", "c1")
    assert chunk.anchor == anchor(child("c1"))
    assert (pack.query, pack.truncated) == ("What is it?", False)


def test_children_of_one_parent_give_one_entry() -> None:
    ranked = [child("c1", parent="p1"), child("c2", parent="p2"), child("c3", parent="p1")]
    pack = build(ranked, {"p1": "c1 c3", "p2": "all of c2"})
    assert ids(pack) == ["c1", "c2"]
    assert pack.deduped_passages == ["c1 c3", "all of c2"]


def test_a_chunk_without_a_stored_parent_keeps_its_own_text() -> None:
    pack = build([child("c1", parent="lost"), child("c2", parent="lost")])
    assert pack.deduped_passages == ["c1", "c2"]


def test_repeated_chunks_and_texts_are_left_out() -> None:
    copy = child("c1").model_copy(update={"id": "copy", "doc_id": "b.md"})
    pack = build([child("c1"), child("c1"), copy, child("c2")], max_evidence=2)
    # Duplicates do not use up the number of entries either.
    assert ids(pack) == ["c1", "c2"]
    assert not pack.truncated


def test_a_repeated_chunk_is_left_out_when_its_parent_does_not_fit() -> None:
    chunk = child("c1", parent="p1")
    assert ids(build([chunk, chunk], {"p1": "word " * 50}, max_tokens=20)) == ["c1"]


def test_no_hits_give_an_empty_pack() -> None:
    pack = build([])
    assert (pack.chunks, pack.deduped_passages, pack.sources) == ([], [], [])
    assert (pack.total_candidates, pack.total_tokens_estimate, pack.truncated) == (0, 0, False)


def test_max_evidence_limits_the_entries() -> None:
    pack = build([child(f"c{n}") for n in range(4)], max_evidence=3)
    assert ids(pack) == ["c0", "c1", "c2"]
    assert not pack.truncated  # only the token budget sets it


def test_the_budget_covers_the_markers_and_separators() -> None:
    ranked = [child("c1", 4), child("c2", 4)]
    needed = (MARKER + 4) + 1 + (MARKER + 4)
    exact = build(ranked, max_tokens=needed)
    assert ids(exact) == ["c1", "c2"]
    assert (exact.total_tokens_estimate, exact.truncated) == (needed, False)
    short = build(ranked, max_tokens=needed - 1)
    assert ids(short) == ["c1"]
    assert (short.total_tokens_estimate, short.truncated) == (MARKER + 4, True)


def test_a_worse_chunk_never_takes_the_place_of_one_that_does_not_fit() -> None:
    pack = build([child("c1", 4), child("c2", 50), child("c3", 1)], max_tokens=20)
    assert ids(pack) == ["c1"]
    assert pack.truncated


def test_a_parent_over_the_budget_leaves_the_chunk_itself() -> None:
    ranked = [child("c1", 3, parent="p1"), child("c2", 3, parent="p2")]
    pack = build(ranked, {"p1": "word " * 50, "p2": "around c2 c2 c2"}, max_tokens=20)
    assert pack.deduped_passages == ["c1 c1 c1", "around c2 c2 c2"]
    assert not pack.truncated


def test_siblings_are_all_kept_when_their_parent_does_not_fit() -> None:
    # Dropping c2 as a sibling would let the worse c3 take its place.
    ranked = [child("c1", 3, parent="p1"), child("c2", 3, parent="p1"), child("c3", 3)]
    pack = build(ranked, {"p1": "word " * 50}, max_tokens=10)
    assert ids(pack) == ["c1", "c2"]
    assert pack.truncated


@pytest.mark.parametrize("max_tokens", [0, 4])
def test_a_budget_smaller_than_the_best_chunk_gives_nothing(max_tokens: int) -> None:
    pack = build([child("c1", 4), child("c2", 1)], {}, max_tokens=max_tokens)
    assert (pack.chunks, pack.truncated, pack.total_tokens_estimate) == ([], True, 0)


def test_random_packs_stay_in_the_budget_and_never_skip_a_better_chunk() -> None:
    rng = random.Random(82)
    counter = WhitespaceTokenCounter()
    for _ in range(300):
        parents = {f"p{n}": f"p{n} " * rng.randint(1, 40) for n in range(4)}
        ranked = [child(f"c{n}", rng.randint(1, 10), rng.choice([*parents, "x"])) for n in range(8)]
        budget = rng.randint(0, 80)
        pack = build(ranked, parents, max_tokens=budget)

        assert pack.total_tokens_estimate == counter.count(pack.context_block()) <= budget
        shown = {chunk.id: chunk.parent_id for chunk in ranked if chunk.id in ids(pack)}
        assert list(shown) == ids(pack)
        if shown:
            last = [chunk.id for chunk in ranked].index(list(shown)[-1])
            for better in ranked[:last]:
                parent = parents.get(better.parent_id)
                assert better.id in shown or parent in pack.deduped_passages


def test_scores_positions_and_sources_describe_the_search() -> None:
    a, b, c = (child(name, doc_id=doc) for name, doc in [("a", "x"), ("b", "y"), ("c", "x")])
    store = InMemoryParentStore()
    builder = EvidencePackBuilder(store, WhitespaceTokenCounter(), anchor, EvidenceConfig())
    pack = builder.build(
        NS,
        "What is it?",
        [ScoredChunk(c, 0.9), ScoredChunk(b, 0.7), ScoredChunk(a, 0.8)],
        candidates=[ScoredChunk(chunk, 0.5) for chunk in (a, b, c, child("d"))],
        dense=[ScoredChunk(b, 0.6), ScoredChunk(a, -0.2)],
    )
    # The order of the input is the rank: diversity can put a lower score first.
    assert ids(pack) == ["c", "b", "a"]
    assert pack.ordering == [2, 1, 0]
    assert pack.total_candidates == 4
    assert [chunk.score for chunk in pack.chunks] == [0.0, 0.6, 0.0]
    assert [chunk.rerank_score for chunk in pack.chunks] == [0.9, 0.7, 0.8]
    assert pack.sources == ["The x book", "The y book"]


def test_a_similarity_over_one_by_rounding_is_one() -> None:
    hit = ScoredChunk(child("c1"), 1.0000001)
    builder = EvidencePackBuilder(
        InMemoryParentStore(), WhitespaceTokenCounter(), anchor, EvidenceConfig()
    )
    pack = builder.build("unknown", "q", [hit], candidates=[hit], dense=[hit])
    assert pack.chunks[0].score == 1.0
