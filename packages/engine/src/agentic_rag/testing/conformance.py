"""Behaviour every adapter must have, one pytest class per port (ADR-0005).

Subclass the class of the port and override its fixtures and nothing else:

    class TestFaissVectorStore(VectorStoreConformance):
        @pytest.fixture
        def store(self, tmp_path: Path) -> VectorStore:
            return FaissVectorStore(tmp_path)

Stores must start empty. An adapter that cannot reach a state a fixture asks for, such as an
LLM without a disabled mode, overrides that fixture with `pytest.skip` and says why.
"""

import math
from collections.abc import Callable, Generator, Sequence
from collections.abc import Set as AbstractSet
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Generic, Protocol, TypeVar

import pytest

from agentic_rag.errors import (
    AgenticRagError,
    BackendUnavailable,
    IndexNotFound,
    LlmDisabled,
    StructuredGenerationError,
)
from agentic_rag.ports import (
    LLM,
    Cache,
    Embedder,
    LexicalIndex,
    ParentStore,
    Reranker,
    TokenCounter,
    VectorStore,
)
from agentic_rag.types import (
    BlockKind,
    Chunk,
    GenerationOptions,
    Message,
    ParentChunk,
    ScoredChunk,
)

# Names that collide when an adapter sanitises them, matches them by substring, or builds a
# query string without escaping.
NAMESPACE = "btc-101"
OTHER_NAMESPACE = "btc_101"
DOC = "keys.md"
OTHER_DOC = "src/it's keys.md"

THREADS = 8

T = TypeVar("T")


def in_threads(calls: Sequence[Callable[[], T]]) -> list[T]:
    """Run the calls in several threads and return their results in order.

    This catches state tied to one thread, such as a SQLite connection. A race may go
    unnoticed, so an adapter with shared state needs its own argument for being safe.
    """
    with ThreadPoolExecutor(THREADS) as pool:
        return [future.result() for future in [pool.submit(call) for call in calls]]


def make_chunk(
    chunk_id: str, text: str = "key", *, namespace: str = NAMESPACE, doc_id: str = DOC
) -> Chunk:
    """Build a chunk with every field set."""
    return Chunk(
        id=chunk_id,
        parent_id=f"parent of {chunk_id}",
        doc_id=doc_id,
        namespace=namespace,
        text=text,
        kind=BlockKind.CODE,
        section="Chiavi è 鍵",
        page=3,
        slide=4,
        token_count=7,
        line_start=5,
        line_end=6,
    )


class _DocumentStore(Protocol):
    def delete(self, namespace: str, doc_id: str) -> None: ...

    def drop(self, namespace: str) -> None: ...


S = TypeVar("S", bound=_DocumentStore)


class _DocumentStoreConformance(Generic[S]):
    """Rules shared by the ports that store documents: replace, delete, drop, namespaces."""

    @pytest.fixture
    def store(self) -> S:
        """Return an empty store."""
        raise NotImplementedError

    def write(
        self, store: S, chunks: Sequence[Chunk], *, namespace: str = NAMESPACE, doc_id: str = DOC
    ) -> None:
        """Replace a document with these chunks, or with parents that have the same ids."""
        raise NotImplementedError

    def read(self, store: S, namespace: str = NAMESPACE) -> list[tuple[str, str]]:
        """Return the id and text of everything in the namespace, sorted."""
        raise NotImplementedError

    def assert_no_namespace(self, store: S, namespace: str = NAMESPACE) -> None:
        """Check what the port does with a namespace that does not exist."""
        raise NotImplementedError

    def test_replace_stores_the_document(self, store: S) -> None:
        self.write(store, [make_chunk("c1", "key one"), make_chunk("c2", "key two")])
        assert self.read(store) == [("c1", "key one"), ("c2", "key two")]

    def test_replace_leaves_nothing_of_the_old_version(self, store: S) -> None:
        self.write(store, [make_chunk("c1", "key old"), make_chunk("c2"), make_chunk("c3")])
        self.write(store, [make_chunk("c1", "key new")])
        assert self.read(store) == [("c1", "key new")]

    def test_replace_keeps_the_other_documents(self, store: S) -> None:
        self.write(store, [make_chunk("c1", doc_id=OTHER_DOC)], doc_id=OTHER_DOC)
        self.write(store, [make_chunk("c2")])
        self.write(store, [make_chunk("c3")])
        assert self.read(store) == [("c1", "key"), ("c3", "key")]

    def test_replace_can_be_repeated(self, store: S) -> None:
        for _ in range(2):
            self.write(store, [make_chunk("c1"), make_chunk("c2")])
        assert self.read(store) == [("c1", "key"), ("c2", "key")]

    def test_replace_with_nothing_empties_the_document(self, store: S) -> None:
        self.write(store, [make_chunk("c1")])
        self.write(store, [])
        assert self.read(store) == []

    @pytest.mark.parametrize(
        "foreign",
        [
            make_chunk("c3", namespace=OTHER_NAMESPACE),
            make_chunk("c3", doc_id=OTHER_DOC),
        ],
        ids=["namespace", "document"],
    )
    def test_replace_rejects_a_foreign_chunk_and_writes_nothing(
        self, store: S, foreign: Chunk
    ) -> None:
        self.write(store, [make_chunk("c1")])
        with pytest.raises(ValueError):
            self.write(store, [make_chunk("c2"), foreign])
        assert self.read(store) == [("c1", "key")]

    def test_delete_removes_only_that_document(self, store: S) -> None:
        self.write(store, [make_chunk("c1"), make_chunk("c2")])
        self.write(store, [make_chunk("c3", doc_id=OTHER_DOC)], doc_id=OTHER_DOC)
        store.delete(NAMESPACE, DOC)
        assert self.read(store) == [("c3", "key")]

    def test_delete_can_be_repeated_and_keeps_the_namespace(self, store: S) -> None:
        self.write(store, [make_chunk("c1")])
        for _ in range(2):
            store.delete(NAMESPACE, DOC)
            assert self.read(store) == []

    def test_delete_and_drop_of_an_absent_namespace_do_nothing(self, store: S) -> None:
        store.delete(NAMESPACE, DOC)
        store.drop(NAMESPACE)
        self.assert_no_namespace(store)

    def test_drop_removes_the_namespace_and_can_be_repeated(self, store: S) -> None:
        self.write(store, [make_chunk("c1")])
        for _ in range(2):
            store.drop(NAMESPACE)
            self.assert_no_namespace(store)

    def test_a_dropped_namespace_can_be_written_again(self, store: S) -> None:
        self.write(store, [make_chunk("c1", doc_id=OTHER_DOC)], doc_id=OTHER_DOC)
        store.drop(NAMESPACE)
        self.write(store, [make_chunk("c2")])
        assert self.read(store) == [("c2", "key")]

    def test_a_namespace_never_shows_the_content_of_another(self, store: S) -> None:
        self.write(store, [make_chunk("c1", "key mine"), make_chunk("c2")])
        self.assert_no_namespace(store, OTHER_NAMESPACE)

        # The same document and chunk ids in both namespaces.
        theirs = make_chunk("c1", "key theirs", namespace=OTHER_NAMESPACE)
        self.write(store, [theirs], namespace=OTHER_NAMESPACE)
        assert self.read(store) == [("c1", "key mine"), ("c2", "key")]
        assert self.read(store, OTHER_NAMESPACE) == [("c1", "key theirs")]

    def test_delete_and_drop_leave_other_namespaces_alone(self, store: S) -> None:
        self.write(store, [make_chunk("c1")])
        self.write(store, [make_chunk("c1", namespace=OTHER_NAMESPACE)], namespace=OTHER_NAMESPACE)
        store.delete(NAMESPACE, DOC)
        assert self.read(store, OTHER_NAMESPACE) == [("c1", "key")]
        store.drop(NAMESPACE)
        assert self.read(store, OTHER_NAMESPACE) == [("c1", "key")]

    def test_threads_can_write_and_read_together(self, store: S) -> None:
        self.write(store, [])

        def work(number: int) -> None:
            doc_id = f"doc-{number}"
            self.write(store, [make_chunk(f"c{number}", doc_id=doc_id)], doc_id=doc_id)
            assert (f"c{number}", "key") in self.read(store)

        in_threads([lambda n=n: work(n) for n in range(THREADS)])
        assert self.read(store) == [(f"c{n}", "key") for n in range(THREADS)]


class _IndexConformance(_DocumentStoreConformance[S]):
    """Rules shared by the two searchable ports."""

    def find(
        self,
        store: S,
        k: int = 100,
        *,
        namespace: str = NAMESPACE,
        doc_ids: AbstractSet[str] | None = None,
    ) -> list[ScoredChunk]:
        """Run a search that matches every chunk whose text contains "key"."""
        raise NotImplementedError

    def read(self, store: S, namespace: str = NAMESPACE) -> list[tuple[str, str]]:
        hits = self.find(store, namespace=namespace)
        return sorted((hit.chunk.id, hit.chunk.text) for hit in hits)

    def assert_no_namespace(self, store: S, namespace: str = NAMESPACE) -> None:
        doc_filters: list[set[str] | None] = [None, {DOC}, set()]
        for doc_ids in doc_filters:
            with pytest.raises(IndexNotFound) as caught:
                self.find(store, namespace=namespace, doc_ids=doc_ids)
            assert caught.value.backend

    def write_two_documents(self, store: S) -> None:
        self.write(store, [make_chunk("c1"), make_chunk("c2")])
        self.write(store, [make_chunk("c3", doc_id=OTHER_DOC)], doc_id=OTHER_DOC)

    def test_search_returns_the_chunk_as_it_was_written(self, store: S) -> None:
        full = make_chunk("c1")
        optional = ("section", "page", "slide", "line_start", "line_end")
        bare = full.model_copy(update={"id": "c2", **dict.fromkeys(optional)})
        self.write(store, [full, bare])
        hits = self.find(store)
        assert sorted((hit.chunk for hit in hits), key=lambda chunk: chunk.id) == [full, bare]

    @pytest.mark.parametrize(("k", "expected"), [(1, 1), (2, 2), (100, 3)])
    def test_search_returns_up_to_k_chunks(self, store: S, k: int, expected: int) -> None:
        self.write_two_documents(store)
        assert len(self.find(store, k)) == expected

    def test_search_rejects_a_negative_k(self, store: S) -> None:
        self.write_two_documents(store)
        with pytest.raises(ValueError):
            self.find(store, -1)

    @pytest.mark.parametrize(
        ("doc_ids", "expected"),
        [
            (None, {"c1", "c2", "c3"}),
            ({DOC, OTHER_DOC}, {"c1", "c2", "c3"}),
            ({DOC}, {"c1", "c2"}),
            ({OTHER_DOC, "absent.md"}, {"c3"}),
            ({"absent.md"}, set()),
            (set(), set()),
        ],
        ids=["none", "both", "one", "one and absent", "absent", "empty"],
    )
    def test_doc_ids_restrict_the_search(
        self, store: S, doc_ids: set[str] | None, expected: set[str]
    ) -> None:
        self.write_two_documents(store)
        assert {hit.chunk.id for hit in self.find(store, doc_ids=doc_ids)} == expected

    def test_doc_ids_apply_before_the_top_k_are_chosen(self, store: S) -> None:
        # Filtering afterwards loses one of the two: only one chunk is first overall.
        self.write_two_documents(store)
        for doc_id in (DOC, OTHER_DOC):
            assert [hit.chunk.doc_id for hit in self.find(store, 1, doc_ids={doc_id})] == [doc_id]


class VectorStoreConformance(_IndexConformance[VectorStore]):
    """Rules of `VectorStore`. The vectors have three dimensions."""

    def write(
        self,
        store: VectorStore,
        chunks: Sequence[Chunk],
        *,
        namespace: str = NAMESPACE,
        doc_id: str = DOC,
    ) -> None:
        store.replace(namespace, doc_id, chunks, [[1.0, 0.0, 0.0] for _ in chunks])

    def find(
        self,
        store: VectorStore,
        k: int = 100,
        *,
        namespace: str = NAMESPACE,
        doc_ids: AbstractSet[str] | None = None,
    ) -> list[ScoredChunk]:
        return store.search(namespace, [1.0, 0.0, 0.0], k, doc_ids=doc_ids)

    def test_search_ranks_by_cosine_similarity(self, store: VectorStore) -> None:
        # The longest vector is not the closest, so a dot product gives another order.
        vectors = [[-2.0, 0.0, 0.0], [9.0, 9.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 1.0]]
        chunks = [make_chunk(name) for name in ("opposite", "diagonal", "same", "orthogonal")]
        store.replace(NAMESPACE, DOC, chunks, vectors)

        hits = store.search(NAMESPACE, [3.0, 0.0, 0.0], 4)

        assert [hit.chunk.id for hit in hits] == ["same", "diagonal", "orthogonal", "opposite"]
        expected = [1.0, math.sqrt(0.5), 0.0, -1.0]
        assert [hit.score for hit in hits] == pytest.approx(expected, abs=1e-4)

    def test_replace_updates_the_vector_of_a_chunk(self, store: VectorStore) -> None:
        store.replace(NAMESPACE, DOC, [make_chunk("c1")], [[1.0, 0.0, 0.0]])
        store.replace(NAMESPACE, DOC, [make_chunk("c1")], [[0.0, 1.0, 0.0]])
        (hit,) = store.search(NAMESPACE, [0.0, 1.0, 0.0], 5)
        assert hit.score == pytest.approx(1.0, abs=1e-4)

    @pytest.mark.parametrize("count", [1, 3])
    def test_replace_rejects_a_different_number_of_vectors(
        self, store: VectorStore, count: int
    ) -> None:
        self.write(store, [make_chunk("c1")])
        with pytest.raises(ValueError):
            store.replace(
                NAMESPACE, DOC, [make_chunk("c2"), make_chunk("c3")], [[1.0, 0.0, 0.0]] * count
            )
        assert self.read(store) == [("c1", "key")]

    @pytest.mark.parametrize("vector", [[1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    def test_search_rejects_a_vector_of_another_length(
        self, store: VectorStore, vector: list[float]
    ) -> None:
        self.write(store, [make_chunk("c1")])
        with pytest.raises(ValueError):
            store.search(NAMESPACE, vector, 5)


class LexicalIndexConformance(_IndexConformance[LexicalIndex]):
    """Rules of `LexicalIndex`. A chunk that shares a word with the query must match."""

    def write(
        self,
        store: LexicalIndex,
        chunks: Sequence[Chunk],
        *,
        namespace: str = NAMESPACE,
        doc_id: str = DOC,
    ) -> None:
        store.replace(namespace, doc_id, chunks)

    def find(
        self,
        store: LexicalIndex,
        k: int = 100,
        *,
        namespace: str = NAMESPACE,
        doc_ids: AbstractSet[str] | None = None,
    ) -> list[ScoredChunk]:
        return store.search(namespace, "key", k, doc_ids=doc_ids)

    def test_search_ranks_the_matching_chunks_and_leaves_out_the_rest(
        self, store: LexicalIndex
    ) -> None:
        texts = {"none": "block height", "one": "wallet address", "both": "wallet seed"}
        self.write(store, [make_chunk(name, text) for name, text in texts.items()])

        hits = store.search(NAMESPACE, "wallet seed", 5)

        assert [hit.chunk.id for hit in hits] == ["both", "one"]
        assert hits[0].score > hits[1].score > 0
        assert store.search(NAMESPACE, "tiramisu", 5) == []

    def test_search_reads_the_query_as_plain_text(self, store: LexicalIndex) -> None:
        self.write(store, [make_chunk("c1", "wallet seed"), make_chunk("c2", "block height")])
        hits = store.search(NAMESPACE, 'what\'s a "seed" (in: my* wallet)? -block AND', 1)
        assert [hit.chunk.id for hit in hits] == ["c1"]
        assert store.search(NAMESPACE, "", 5) == []

    def test_replace_forgets_the_old_words(self, store: LexicalIndex) -> None:
        self.write(store, [make_chunk("c1", "wallet seed")])
        self.write(store, [make_chunk("c1", "block height")])
        assert store.search(NAMESPACE, "seed", 5) == []
        assert [hit.chunk.id for hit in store.search(NAMESPACE, "height", 5)] == ["c1"]


class ParentStoreConformance(_DocumentStoreConformance[ParentStore]):
    """Rules of `ParentStore`."""

    def parent(self, chunk: Chunk) -> ParentChunk:
        return ParentChunk.model_validate(chunk.model_dump(include=set(ParentChunk.model_fields)))

    def write(
        self,
        store: ParentStore,
        chunks: Sequence[Chunk],
        *,
        namespace: str = NAMESPACE,
        doc_id: str = DOC,
    ) -> None:
        store.replace(namespace, doc_id, [self.parent(chunk) for chunk in chunks])

    def read(self, store: ParentStore, namespace: str = NAMESPACE) -> list[tuple[str, str]]:
        found = store.get_many(namespace, [f"c{number}" for number in range(THREADS)])
        assert all(key == parent.id for key, parent in found.items())
        return sorted((parent.id, parent.text) for parent in found.values())

    def assert_no_namespace(self, store: ParentStore, namespace: str = NAMESPACE) -> None:
        assert self.read(store, namespace) == []

    def test_get_many_returns_the_parents_found(self, store: ParentStore) -> None:
        full = self.parent(make_chunk("c1"))
        bare = full.model_copy(update={"id": "c2", "section": None, "page": None, "slide": None})
        store.replace(NAMESPACE, DOC, [full, bare])
        other = self.parent(make_chunk("c3", doc_id=OTHER_DOC))
        store.replace(NAMESPACE, OTHER_DOC, [other])

        found = store.get_many(NAMESPACE, ["c3", "absent", "c1", "c1"])

        assert found == {"c1": full, "c3": other}
        assert store.get_many(NAMESPACE, ["c2"]) == {"c2": bare}
        assert store.get_many(NAMESPACE, []) == {}


class EmbedderConformance:
    """Rules of `Embedder`."""

    TEXTS = ("A private key signs transactions.", "Blocks are chained by hash.", "Una frase è qui.")

    @pytest.fixture
    def embedder(self) -> Embedder:
        """Return a working embedder."""
        raise NotImplementedError

    def assert_close(self, left: Sequence[float], right: Sequence[float]) -> None:
        # Batching changes the last digits of a real model.
        assert left == pytest.approx(right, abs=1e-3)

    def test_every_vector_has_the_declared_dimension(self, embedder: Embedder) -> None:
        assert embedder.dimension > 0
        for vector in [*embedder.embed_passages(self.TEXTS), embedder.embed_query("key")]:
            assert isinstance(vector, list)
            assert len(vector) == embedder.dimension
            assert all(isinstance(value, float) and math.isfinite(value) for value in vector)

    def test_passages_come_back_in_order_in_any_number(self, embedder: Embedder) -> None:
        assert embedder.embed_passages([]) == []
        single = [embedder.embed_passages([text])[0] for text in self.TEXTS]
        assert single[0] != pytest.approx(single[1], abs=1e-3)

        vectors = embedder.embed_passages(self.TEXTS * 50)

        assert len(vectors) == len(self.TEXTS) * 50
        for index, vector in enumerate(vectors):
            self.assert_close(vector, single[index % len(single)])

    def test_the_same_query_gives_the_same_vector(self, embedder: Embedder) -> None:
        self.assert_close(embedder.embed_query("key"), embedder.embed_query("key"))

    def test_a_text_over_the_token_limit_is_rejected(self, embedder: Embedder) -> None:
        assert embedder.max_tokens > 0
        too_long = "key " * (embedder.max_tokens + 1)
        with pytest.raises(ValueError):
            embedder.embed_query(too_long)
        with pytest.raises(ValueError):
            embedder.embed_passages(["key", too_long, "key"])

    def test_threads_get_the_same_vectors(self, embedder: Embedder) -> None:
        texts = [f"key number {number}" for number in range(THREADS * 2)]
        together = in_threads([lambda t=text: embedder.embed_query(t) for text in texts])
        for text, vector in zip(texts, together, strict=True):
            self.assert_close(vector, embedder.embed_query(text))


class RerankerConformance:
    """Rules of `Reranker`."""

    # Lexical scores have no upper bound and cosine similarity can be negative.
    CANDIDATES = tuple(
        ScoredChunk(make_chunk(chunk_id, text), score)
        for chunk_id, text, score in [
            ("c1", "A wallet stores private keys.", 7.3),
            ("c2", "A block has a header.", 0.4),
            ("c3", "A seed phrase restores a wallet.", 0.4),
            ("c4", "Tiramisu needs coffee.", -0.2),
        ]
    )

    @pytest.fixture
    def reranker(self) -> Reranker:
        """Return a working reranker."""
        raise NotImplementedError

    def test_every_candidate_comes_back_scored_and_sorted(self, reranker: Reranker) -> None:
        ranked = reranker.rerank("How do I restore a wallet?", self.CANDIDATES)

        def by_id(hits: Sequence[ScoredChunk]) -> list[Chunk]:
            return sorted((hit.chunk for hit in hits), key=lambda chunk: chunk.id)

        assert by_id(ranked) == by_id(self.CANDIDATES)
        scores = [hit.score for hit in ranked]
        assert all(0 <= score <= 1 for score in scores)
        assert scores == sorted(scores, reverse=True)

    def test_no_candidates_give_no_results(self, reranker: Reranker) -> None:
        assert reranker.rerank("wallet", []) == []

    def test_threads_get_complete_results(self, reranker: Reranker) -> None:
        results = in_threads(
            [lambda: reranker.rerank("wallet", self.CANDIDATES) for _ in range(THREADS)]
        )
        assert [len(result) for result in results] == [len(self.CANDIDATES)] * THREADS


def _generate(llm: LLM, messages: Sequence[Message]) -> object:
    return llm.generate(messages)


def _stream(llm: LLM, messages: Sequence[Message]) -> object:
    return list(llm.stream(messages))


def _generate_json(llm: LLM, messages: Sequence[Message]) -> object:
    return llm.generate_json(messages, LLMConformance.SCHEMA)


class LLMConformance:
    """Rules of `LLM`."""

    MESSAGES = (
        Message("system", "Answer from the evidence and cite it."),
        Message("user", "What is a seed?"),
        Message("assistant", "Please share the evidence."),
        Message("user", "[ref_1] A seed phrase restores a wallet."),
    )
    SCHEMA: dict[str, Any] = {  # noqa: RUF012
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }

    @pytest.fixture
    def llm(self) -> LLM:
        """Return a working model."""
        raise NotImplementedError

    @pytest.fixture
    def disabled_llm(self) -> LLM:
        """Return an adapter whose backend runs without a model."""
        raise NotImplementedError

    @pytest.fixture
    def unavailable_llm(self) -> LLM:
        """Return an adapter whose backend cannot be reached."""
        raise NotImplementedError

    @pytest.mark.parametrize(
        "options", [GenerationOptions(), GenerationOptions(temperature=0.0, thinking=True)]
    )
    def test_answers_are_text_without_reasoning(self, llm: LLM, options: GenerationOptions) -> None:
        for answer in (
            llm.generate(self.MESSAGES, options),
            "".join(llm.stream(self.MESSAGES, options)),
        ):
            assert answer.strip()
            assert "<think" not in answer

    def test_closing_a_stream_releases_the_model(self, llm: LLM) -> None:
        stream = llm.stream(self.MESSAGES)
        assert isinstance(stream, Generator)
        next(stream)
        stream.close()
        assert list(stream) == []
        assert llm.generate(self.MESSAGES)

    def test_json_follows_the_schema(self, llm: LLM) -> None:
        result = llm.generate_json(self.MESSAGES, self.SCHEMA)
        assert isinstance(result, dict)
        assert isinstance(result["answer"], str)

    def test_json_that_cannot_be_valid_raises_with_the_details(self, llm: LLM) -> None:
        impossible = {
            "type": "object",
            "properties": {"answer": {"type": "integer", "minimum": 1, "maximum": 0}},
            "required": ["answer"],
        }
        with pytest.raises(StructuredGenerationError) as caught:
            llm.generate_json(self.MESSAGES, impossible)
        assert caught.value.backend
        assert caught.value.errors
        assert caught.value.raw

    @pytest.mark.parametrize("call", [_generate, _stream, _generate_json])
    @pytest.mark.parametrize(
        ("fixture", "error"),
        [("disabled_llm", LlmDisabled), ("unavailable_llm", BackendUnavailable)],
    )
    def test_every_method_raises_the_error_of_the_backend(
        self,
        request: pytest.FixtureRequest,
        fixture: str,
        error: type[AgenticRagError],
        call: Callable[[LLM, Sequence[Message]], object],
    ) -> None:
        llm: LLM = request.getfixturevalue(fixture)
        with pytest.raises(error) as caught:
            call(llm, self.MESSAGES)
        assert caught.value.backend

    def test_threads_all_get_an_answer(self, llm: LLM) -> None:
        assert all(in_threads([lambda: llm.generate(self.MESSAGES) for _ in range(THREADS)]))


class CacheConformance:
    """Rules of `Cache`."""

    QUERY = "What is a seed?"

    @pytest.fixture
    def cache(self) -> Cache:
        """Return an empty cache."""
        raise NotImplementedError

    @staticmethod
    def put(cache: Cache, namespace: str, kind: str, query: str, value: str) -> None:
        """Store a value under the current version."""
        cache.put(namespace, kind, query, value, version=cache.version(namespace))

    @pytest.mark.parametrize("value", ['{"answer": "è 鍵"}', ""])
    def test_get_returns_the_stored_value(self, cache: Cache, value: str) -> None:
        self.put(cache, NAMESPACE, "chat", self.QUERY, value)
        assert cache.get(NAMESPACE, "chat", self.QUERY) == value

    def test_get_returns_none_for_an_unknown_query(self, cache: Cache) -> None:
        assert cache.get(NAMESPACE, "chat", self.QUERY) is None
        self.put(cache, NAMESPACE, "chat", self.QUERY, "value")
        assert cache.get(NAMESPACE, "chat", "How long does tiramisu rest in the fridge?") is None

    def test_put_overwrites(self, cache: Cache) -> None:
        self.put(cache, NAMESPACE, "chat", self.QUERY, "old")
        self.put(cache, NAMESPACE, "chat", self.QUERY, "new")
        assert cache.get(NAMESPACE, "chat", self.QUERY) == "new"

    def test_namespaces_are_isolated(self, cache: Cache) -> None:
        self.put(cache, NAMESPACE, "chat", self.QUERY, "mine")
        assert cache.get(OTHER_NAMESPACE, "chat", self.QUERY) is None
        self.put(cache, OTHER_NAMESPACE, "chat", self.QUERY, "theirs")
        assert cache.get(NAMESPACE, "chat", self.QUERY) == "mine"

    def test_kinds_are_isolated(self, cache: Cache) -> None:
        self.put(cache, NAMESPACE, "chat", self.QUERY, "an explanation")
        assert cache.get(NAMESPACE, "quiz", self.QUERY) is None
        self.put(cache, NAMESPACE, "quiz", self.QUERY, "a quiz")
        assert cache.get(NAMESPACE, "chat", self.QUERY) == "an explanation"

    def test_drop_empties_one_namespace_and_can_be_repeated(self, cache: Cache) -> None:
        cache.drop(NAMESPACE)
        for kind in ("chat", "quiz"):
            self.put(cache, NAMESPACE, kind, self.QUERY, "mine")
        self.put(cache, OTHER_NAMESPACE, "chat", self.QUERY, "theirs")
        for _ in range(2):
            cache.drop(NAMESPACE)
            assert cache.get(NAMESPACE, "chat", self.QUERY) is None
            assert cache.get(NAMESPACE, "quiz", self.QUERY) is None
        assert cache.get(OTHER_NAMESPACE, "chat", self.QUERY) == "theirs"

    def test_the_version_changes_only_with_drop(self, cache: Cache) -> None:
        version, other = cache.version(NAMESPACE), cache.version(OTHER_NAMESPACE)
        self.put(cache, NAMESPACE, "chat", self.QUERY, "value")
        assert cache.version(NAMESPACE) == version
        cache.drop(NAMESPACE)
        assert cache.version(NAMESPACE) != version
        assert cache.version(OTHER_NAMESPACE) == other

    def test_an_answer_that_ends_after_a_drop_is_never_returned(self, cache: Cache) -> None:
        version = cache.version(NAMESPACE)
        cache.drop(NAMESPACE)
        cache.put(NAMESPACE, "chat", self.QUERY, "from a deleted document", version=version)
        assert cache.get(NAMESPACE, "chat", self.QUERY) is None
        assert cache.version(NAMESPACE) != version
        assert cache.get(NAMESPACE, "chat", self.QUERY) is None

    def test_threads_agree_on_the_version(self, cache: Cache) -> None:
        def work(number: int) -> str | None:
            self.put(cache, NAMESPACE, "chat", str(number), str(number))
            return cache.get(NAMESPACE, "chat", str(number))

        results = in_threads([lambda n=n: work(n) for n in range(THREADS)])
        assert results == [str(number) for number in range(THREADS)]


class TokenCounterConformance:
    """Rules of `TokenCounter`."""

    @pytest.fixture
    def counter(self) -> TokenCounter:
        """Return a working counter."""
        raise NotImplementedError

    def test_every_word_counts_without_truncation(self, counter: TokenCounter) -> None:
        # A tokenizer that truncates would hide the texts an embedder rejects.
        assert 0 <= counter.count("") < counter.count("key")
        for words in (1, 10, 10_000):
            assert counter.count("key " * words) >= words

    def test_threads_get_the_same_counts(self, counter: TokenCounter) -> None:
        counts = in_threads([lambda n=n: counter.count("key " * n) for n in range(1, 17)])
        assert counts == [counter.count("key " * n) for n in range(1, 17)]
