"""The whole retrieval on the in-memory fakes, with each step failing in turn."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal

import pytest
from agentic_rag.adapters.lexical.bm25 import BM25Index
from agentic_rag.adapters.memory import (
    EchoLLM,
    HashEmbedder,
    InMemoryParentStore,
    InMemoryVectorStore,
    PassthroughReranker,
    WhitespaceTokenCounter,
)
from agentic_rag.config import EvidenceConfig, RetrievalConfig
from agentic_rag.errors import AgenticRagError, BackendUnavailable, IndexNotFound, LlmDisabled
from agentic_rag.evidence.builder import EvidencePackBuilder
from agentic_rag.retrieval.compressor import Compressor
from agentic_rag.retrieval.hybrid import HybridRetriever, RetrievalResult
from agentic_rag.testing.conformance import make_chunk
from agentic_rag.types import Chunk, CitationAnchor, ParentChunk, ScoredChunk

NS = "library"
QUESTION = "restore a lost wallet"
TEXTS = {
    "seed": "a seed phrase can restore a lost wallet",
    "copy": "a seed phrase can often restore a lost wallet",
    "keys": "this wallet stores private keys",
    "block": "a miner can find a block",
}
CONFIG = RetrievalConfig(top_k=2, mmr_lambda=0.5)


def anchor(chunk: Chunk) -> CitationAnchor:
    return CitationAnchor(
        doc_id=chunk.doc_id,
        doc_name=chunk.doc_id,
        citation_label=chunk.id,
        chunk_id=chunk.id,
        kind=chunk.kind,
    )


def make_retriever(config: RetrievalConfig = CONFIG) -> HybridRetriever:
    """Index every text as a document with one chunk and one parent."""
    embedder = HashEmbedder()
    vectors, lexical, parents = InMemoryVectorStore(), BM25Index(), InMemoryParentStore()
    for name, text in TEXTS.items():
        chunk = make_chunk(name, text, namespace=NS, doc_id=name)
        parent = ParentChunk(
            id=chunk.parent_id, doc_id=name, namespace=NS, text=f"Before. {text} After."
        )
        vectors.replace(NS, name, [chunk], embedder.embed_passages([text]))
        lexical.replace(NS, name, [chunk])
        parents.replace(NS, name, [parent])
    return HybridRetriever(
        embedder=embedder,
        vector_store=vectors,
        lexical_index=lexical,
        reranker=PassthroughReranker(),
        parent_store=parents,
        evidence_builder=EvidencePackBuilder(WhitespaceTokenCounter(), anchor, EvidenceConfig()),
        config=config,
    )


@pytest.fixture
def retriever() -> HybridRetriever:
    return make_retriever()


@pytest.fixture
def fail(monkeypatch: pytest.MonkeyPatch, retriever: HybridRetriever) -> Callable[..., None]:
    """Return a function that makes a method of one backend raise."""

    def fail(backend: str, method: str, error: type[AgenticRagError] = BackendUnavailable) -> None:
        def broken(*args: object, **kwargs: object) -> Any:
            raise error(f"{method} is down", backend=backend)

        monkeypatch.setattr(getattr(retriever, backend), method, broken)

    return fail


def ids(result: RetrievalResult) -> list[str]:
    return [chunk.chunk_id for chunk in result.pack.chunks]


def test_a_question_gives_ranked_evidence_in_its_context(retriever: HybridRetriever) -> None:
    result = retriever.retrieve(NS, QUESTION)

    # "copy" is as relevant as "seed" and says nothing new.
    assert ids(result) == ["seed", "keys"]
    assert result.pack.query == QUESTION
    assert result.pack.deduped_passages == [
        f"Before. {TEXTS['seed']} After.",
        f"Before. {TEXTS['keys']} After.",
    ]
    assert result.pack.total_candidates == 4
    assert result.pack.ordering == [0, 2]
    assert [chunk.rerank_score for chunk in result.pack.chunks] == [1, pytest.approx(1 / 3)]
    assert result.pack.chunks[0].score > result.pack.chunks[1].score > 0
    assert result.warnings == []


def test_the_settings_reach_every_step() -> None:
    config = RetrievalConfig(retrieve_k=3, top_k=3, mmr_lambda=1, fusion="rrf")
    result = make_retriever(config).retrieve(NS, QUESTION)
    assert ids(result) == ["seed", "copy", "keys"]
    assert result.pack.total_candidates == 3


def test_the_order_of_the_reranker_is_used(
    retriever: HybridRetriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    def block_first(query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        assert query == QUESTION
        scored = [ScoredChunk(hit.chunk, float(hit.chunk.id == "block")) for hit in candidates]
        return sorted(scored, key=lambda hit: hit.score, reverse=True)

    monkeypatch.setattr(retriever.reranker, "rerank", block_first)
    result = retriever.retrieve(NS, QUESTION)
    assert ids(result)[0] == "block"
    assert result.pack.ordering[0] == 3


def test_startup_warnings_are_in_every_result(retriever: HybridRetriever) -> None:
    retriever = replace(retriever, warnings=["results are not reranked"])
    for _ in range(2):
        assert retriever.retrieve(NS, QUESTION).warnings == ["results are not reranked"]


@pytest.mark.parametrize("error", [BackendUnavailable, IndexNotFound])
@pytest.mark.parametrize(
    ("backend", "method", "label"),
    [
        ("vector_store", "search", "dense"),
        ("lexical_index", "search", "lexical"),
    ],
)
def test_one_search_is_enough_and_the_other_leaves_a_warning(
    retriever: HybridRetriever,
    fail: Callable[..., None],
    backend: str,
    method: str,
    label: str,
    error: type[AgenticRagError],
) -> None:
    fail(backend, method, error)
    result = retriever.retrieve(NS, QUESTION)
    # The words put "block" third, the vectors "keys".
    assert ids(result) == ["seed", "block" if label == "dense" else "keys"]
    assert (result.pack.chunks[0].score == 0) is (label == "dense")
    assert result.warnings == [f"{label} search skipped: {backend}: {method} is down"]


@pytest.mark.parametrize(
    ("dense", "lexical", "raised"),
    [
        (BackendUnavailable, BackendUnavailable, BackendUnavailable),
        (IndexNotFound, IndexNotFound, IndexNotFound),
        # An outage may hide an index that exists, and a retry can find it.
        (IndexNotFound, BackendUnavailable, BackendUnavailable),
        (BackendUnavailable, IndexNotFound, BackendUnavailable),
    ],
)
def test_without_any_search_the_error_is_raised(
    retriever: HybridRetriever,
    fail: Callable[..., None],
    dense: type[AgenticRagError],
    lexical: type[AgenticRagError],
    raised: type[AgenticRagError],
) -> None:
    fail("vector_store", "search", dense)
    fail("lexical_index", "search", lexical)
    with pytest.raises(raised) as caught:
        retriever.retrieve(NS, QUESTION)
    assert isinstance(caught.value.__cause__, AgenticRagError)


def test_an_unknown_namespace_is_an_error(retriever: HybridRetriever) -> None:
    with pytest.raises(IndexNotFound):
        retriever.retrieve("absent", QUESTION)


@pytest.mark.parametrize("fusion", ["weighted", "rrf"])
def test_without_the_reranker_the_fused_order_is_used(
    fusion: Literal["weighted", "rrf"], monkeypatch: pytest.MonkeyPatch
) -> None:
    retriever = make_retriever(RetrievalConfig(top_k=2, mmr_lambda=0.9, fusion=fusion))

    def broken(*args: object) -> Any:
        raise BackendUnavailable("out of memory", backend="model")

    monkeypatch.setattr(retriever.reranker, "rerank", broken)
    result = retriever.retrieve(NS, QUESTION)
    # Diversity has a small weight here, also against the small scores of RRF.
    assert ids(result) == ["seed", "copy"]
    # 0.0 means that the reranker did not run.
    assert [chunk.rerank_score for chunk in result.pack.chunks] == [0.0, 0.0]
    assert result.warnings == ["results are not reranked: model: out of memory"]


def test_without_vectors_to_compare_the_best_chunks_are_used(
    retriever: HybridRetriever, fail: Callable[..., None]
) -> None:
    fail("embedder", "embed_passages")
    result = retriever.retrieve(NS, QUESTION)
    assert ids(result) == ["seed", "copy"]
    assert result.warnings == ["results may repeat each other: embedder: embed_passages is down"]


def test_without_the_parent_store_the_chunks_are_shown_alone(
    retriever: HybridRetriever, fail: Callable[..., None]
) -> None:
    fail("parent_store", "get_many")
    result = retriever.retrieve(NS, QUESTION)
    assert result.pack.deduped_passages == [TEXTS["seed"], TEXTS["keys"]]
    assert result.warnings == [
        "chunks are shown without the text around them: parent_store: get_many is down"
    ]


def test_a_missing_parent_leaves_a_warning(retriever: HybridRetriever) -> None:
    retriever.parent_store.delete(NS, "seed")
    result = retriever.retrieve(NS, QUESTION)
    assert result.pack.deduped_passages == [TEXTS["seed"], f"Before. {TEXTS['keys']} After."]
    assert result.warnings == ["parents not found: parent of seed"]


def test_a_parent_from_another_version_is_not_shown(retriever: HybridRetriever) -> None:
    other = ParentChunk(id="parent of seed", doc_id="seed", namespace=NS, text="A new version.")
    retriever.parent_store.replace(NS, "seed", [other])
    result = retriever.retrieve(NS, QUESTION)
    assert result.pack.deduped_passages == [TEXTS["seed"], f"Before. {TEXTS['keys']} After."]
    assert result.warnings == ["chunks and parents are from different versions, ingest again: seed"]


def test_every_optional_step_can_fail_at_once(
    retriever: HybridRetriever, fail: Callable[..., None]
) -> None:
    for backend, method in [
        ("embedder", "embed_query"),
        ("embedder", "embed_passages"),
        ("reranker", "rerank"),
        ("parent_store", "get_many"),
    ]:
        fail(backend, method)
    result = retriever.retrieve(NS, QUESTION)
    assert ids(result) == ["seed", "copy"]
    assert result.pack.deduped_passages == [TEXTS["seed"], TEXTS["copy"]]
    assert len(result.warnings) == 4


@pytest.mark.parametrize(
    ("backend", "method"),
    [
        ("vector_store", "search"),
        ("lexical_index", "search"),
        ("reranker", "rerank"),
        ("embedder", "embed_passages"),
        ("parent_store", "get_many"),
    ],
)
def test_a_rejected_request_is_never_hidden(
    retriever: HybridRetriever, fail: Callable[..., None], backend: str, method: str
) -> None:
    # A retry would not help, so somebody has to fix it.
    fail(backend, method, AgenticRagError)
    with pytest.raises(AgenticRagError, match=f"{method} is down"):
        retriever.retrieve(NS, QUESTION)


def test_nothing_found_is_an_empty_pack(retriever: HybridRetriever) -> None:
    for name in TEXTS:
        retriever.vector_store.delete(NS, name)
    result = retriever.retrieve(NS, "tiramisu")
    assert (result.pack.chunks, result.warnings) == ([], [])


def test_the_transformed_question_drives_only_the_dense_search(
    retriever: HybridRetriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    def rerank(query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        assert query == "keys"
        return candidates

    monkeypatch.setattr(retriever.reranker, "rerank", rerank)
    result = replace(retriever, transform=lambda text: TEXTS["block"]).retrieve(NS, "keys")

    similarity = {chunk.chunk_id: chunk.score for chunk in result.pack.chunks}
    assert similarity["block"] == pytest.approx(1)
    # Only "keys" has the word, so without the original question it would not be here.
    assert "keys" in similarity
    assert result.pack.query == "keys"
    assert result.warnings == []


def test_without_the_transform_the_question_is_searched(retriever: HybridRetriever) -> None:
    def broken(question: str) -> str:
        raise LlmDisabled("no model", backend="llm")

    result = replace(retriever, transform=broken).retrieve(NS, QUESTION)
    assert result.pack == retriever.retrieve(NS, QUESTION).pack
    assert result.warnings == ["the question is not transformed: llm: no model"]


def test_a_transformed_question_too_long_to_embed_is_not_used(retriever: HybridRetriever) -> None:
    result = replace(retriever, transform=lambda text: "word " * 600).retrieve(NS, QUESTION)
    assert result.pack == retriever.retrieve(NS, QUESTION).pack
    assert len(result.warnings) == 1
    assert result.warnings[0].startswith("the question is not transformed: ")


def test_a_question_too_long_to_embed_is_searched_by_its_words(retriever: HybridRetriever) -> None:
    result = retriever.retrieve(NS, "restore wallet " * 300)
    assert "seed" in ids(result)
    assert result.warnings == ["dense search skipped: embedder: text is longer than 512 tokens"]


def test_a_question_too_long_to_embed_does_not_hide_that_the_words_cannot_be_searched(
    retriever: HybridRetriever, fail: Callable[..., None]
) -> None:
    fail("lexical_index", "search")
    with pytest.raises(BackendUnavailable):
        retriever.retrieve(NS, "restore wallet " * 300)


def test_an_invalid_vector_is_an_error(
    retriever: HybridRetriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retriever.embedder, "embed_query", lambda text: [1.0])
    with pytest.raises(ValueError):
        retriever.retrieve(NS, QUESTION)


def test_the_compressor_shortens_the_pack(retriever: HybridRetriever) -> None:
    class First(EchoLLM):
        def generate_json(self, *args: object, **kwargs: object) -> dict[str, Any]:
            return {"numbers": [2]}

    compressor = Compressor(First(), WhitespaceTokenCounter())
    result = replace(retriever, compressor=compressor).retrieve(NS, QUESTION)
    assert result.pack.deduped_passages == [
        f"{TEXTS['seed']} After.",
        f"Before. {TEXTS['keys']} After.",
    ]
    assert result.warnings == []


def test_without_the_compressor_the_pack_is_whole(retriever: HybridRetriever) -> None:
    llm = EchoLLM(error=LlmDisabled("no model", backend="llm"))
    compressor = Compressor(llm, WhitespaceTokenCounter())
    result = replace(retriever, compressor=compressor).retrieve(NS, QUESTION)
    assert result.pack == retriever.retrieve(NS, QUESTION).pack
    assert result.warnings == ["the evidence is not compressed: llm: no model"]
