# 0005. Port signatures

- Status: Accepted
- Date: 2026-12-22

## Context

Spec §5.1 lists the ports with indicative signatures. Issue #11 implements them, and both tracks build on them, so they have to be exact first. This ADR checks them against two call sites: `unified_retrieval` in Academy (`bitcoin-academy@b718ea9`, `services/ai/app/rag/retriever.py`) and the `CodeRetriever` of spec §6.

What the Academy code shows:

- `unified_retrieval` is `async`, but only the QVAC call awaits. BM25, reranking, MMR and the SQL parent lookup are synchronous and block the event loop.
- `delete_document` calls a QVAC route that does not exist and ignores the 404, so the vectors of a deleted document stay searchable.
- `reindex_qvac` retries one document with `rebuild=True`. The worker then drops the whole course workspace, ingests that one document, and loses the others. The drop happens before embedding, so a failed embedding leaves the course empty.
- `/generate` and `/stream` answer with a canned Italian sentence when the LLM is disabled, and `/stream` reports failures as an `[ERROR]` token. Callers have to recognise both strings.

## Decision

### 1. Sync or async: every port is synchronous

`LLM.stream` returns a plain generator. An async application offloads one engine call with `asyncio.to_thread`, as Academy's ARQ worker already does for ingestion. Adapters must therefore be safe to call from several threads. Timeouts and transport retries are set in the adapter's constructor.

The main alternative is async ports with sync wrappers. It suits FastAPI and `httpx`, and waiting on a slow LLM would not hold a thread. It is rejected because most adapters are blocking libraries (sentence-transformers, llama-cpp-python, SQLAlchemy sessions, BM25). Each would need its own offloading, and forgetting it blocks the server without an error, which is what Academy does today. `asyncio.run` also fails inside a notebook, where a loop is already running.

Sync ports with an async iterator for `stream` only are rejected too: llama-cpp-python yields synchronously, and research scripts would need an event loop for one method.

### 2. Embedding: two methods, passages in batches and queries one at a time

`embed_passages` takes any number of texts and the adapter splits them into model batches. `embed_query` takes one text. E5-style models need a different prefix for each role; a symmetric model such as GTE-Large implements the second method with the first.

The alternative is one `embed(texts, kind=...)`. It is rejected because a forgotten or wrong `kind` lowers recall without failing.

### 3. Filters: an optional set of document ids

`search` accepts `doc_ids`. `None` means the whole namespace, and an empty set matches nothing. The filter applies before the top `k` are chosen. `LexicalIndex.search` takes the same argument, otherwise fusion would bring back what the dense search excluded.

The alternative is a mapping of field names to accepted values, or a query language with operators. It is rejected because Academy filters only by course, which is the namespace, and `CodeRetriever` only needs to restrict a search to some files. Every operator would have to behave the same in every adapter. Another field needs an amendment to this ADR.

### 4. Namespaces: passed on every call, as the first argument

This includes `ParentStore`, which had no namespace in the spec.

The alternative is a store bound to one namespace. It is rejected because Academy serves many courses from one process and would need a factory or a cache of bound stores, which is one more interface.

Writes work on one document at a time. `replace` takes the place of `upsert`, `add` and `put_many`: an upsert leaves stale chunks behind when a new version of a document has fewer of them. There is no rebuild flag, so reindexing one document cannot touch another, and only `drop` removes a namespace.

### 5. LLM: role and content messages, two options

A `Message` has a role (`system`, `user` or `assistant`) and a text. Retrieved context is part of the message text and is formatted by `agentic_rag.generation`. `GenerationOptions` holds `temperature` and `thinking`, the two settings Academy changes per call. The model, seed, output limit and number of JSON correction rounds belong to the adapter's constructor.

The alternative is `**opts`, as in the spec. It is rejected because a misspelled option would pass type checking and be ignored or fail at run time. Academy's `question`, `context` and `systemPrompt` payload is rejected as well: it cannot express a conversation, and it puts prompt formatting in the backend.

### 6. Errors: five classes under one base, split by what the caller does next

| Error | Raised when | Caller |
|---|---|---|
| `BackendUnavailable` | connection failure, timeout, server error, or a stream that stops early | may retry later, or degrade with a warning |
| `IndexNotFound` | `search` on a namespace never written, or dropped | degrades with a warning, or ingests |
| `LlmDisabled` | any `LLM` method when the backend runs without a model | shows the evidence without an answer |
| `StructuredGenerationError` | no valid JSON after the adapter's correction rounds | reads `errors` and `raw`, may change the prompt |
| `ConfigError` | an adapter or the engine is built with invalid settings | fixes the settings |

A backend that rejects a request for any other reason raises `AgenticRagError` itself, which means that retrying will not help. Every error carries the name of its backend, and adapters chain the original exception with `raise ... from`. Invalid arguments raise `ValueError`.

The alternative is to let each backend's exceptions through. It is rejected because the pipelines would have to import `httpx` or SQLAlchemy to decide whether to degrade.

## Signatures

Value types go in `agentic_rag.types`, protocols in `agentic_rag.ports`, errors in `agentic_rag.errors`. The first docstring line of each method is its summary.

```python
from collections.abc import Generator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeAlias, runtime_checkable

from agentic_rag.types import Chunk, Namespace, ParentChunk

Vector: TypeAlias = list[float]


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk with its score. Higher is better."""

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Message:
    """One turn of a conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class GenerationOptions:
    """Settings of one generation. A temperature of None means the adapter's default."""

    temperature: float | None = None
    thinking: bool = False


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


@runtime_checkable
class VectorStore(Protocol):
    """Dense index of chunks."""

    def replace(
        self,
        namespace: Namespace,
        doc_id: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Vector],
    ) -> None:
        """Make these the only chunks of the document, creating the namespace if needed."""

    def search(
        self,
        namespace: Namespace,
        vector: Vector,
        k: int,
        *,
        doc_ids: AbstractSet[str] | None = None,
    ) -> list[ScoredChunk]:
        """Return up to k chunks by descending cosine similarity."""

    def delete(self, namespace: Namespace, doc_id: str) -> None:
        """Remove every chunk of one document."""

    def drop(self, namespace: Namespace) -> None:
        """Remove the namespace and everything in it."""


@runtime_checkable
class LexicalIndex(Protocol):
    """Keyword index of chunks."""

    def replace(self, namespace: Namespace, doc_id: str, chunks: Sequence[Chunk]) -> None:
        """Make these the only chunks of the document, creating the namespace if needed."""

    def search(
        self,
        namespace: Namespace,
        query: str,
        k: int,
        *,
        doc_ids: AbstractSet[str] | None = None,
    ) -> list[ScoredChunk]:
        """Return up to k chunks with a positive score, by descending score."""

    def delete(self, namespace: Namespace, doc_id: str) -> None:
        """Remove every chunk of one document."""

    def drop(self, namespace: Namespace) -> None:
        """Remove the namespace and everything in it."""


@runtime_checkable
class ParentStore(Protocol):
    """Parent chunks, looked up by id."""

    def replace(self, namespace: Namespace, doc_id: str, parents: Sequence[ParentChunk]) -> None:
        """Make these the only parents of the document, creating the namespace if needed."""

    def get_many(self, namespace: Namespace, ids: Sequence[str]) -> dict[str, ParentChunk]:
        """Return the parents found, keyed by id. Unknown ids are left out."""

    def delete(self, namespace: Namespace, doc_id: str) -> None:
        """Remove every parent of one document."""

    def drop(self, namespace: Namespace) -> None:
        """Remove the namespace and everything in it."""


@runtime_checkable
class Reranker(Protocol):
    """Scores candidates against the query."""

    def rerank(self, query: str, candidates: Sequence[ScoredChunk]) -> list[ScoredChunk]:
        """Return every candidate with a new score in [0, 1], best first."""


@runtime_checkable
class LLM(Protocol):
    """Text generation. Reasoning text is never part of the output."""

    def generate(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> str:
        """Return the complete answer."""

    def stream(
        self, messages: Sequence[Message], options: GenerationOptions = GenerationOptions()
    ) -> Generator[str, None, None]:
        """Yield the answer in pieces. Closing the generator releases the model."""

    def generate_json(
        self,
        messages: Sequence[Message],
        schema: Mapping[str, Any],
        options: GenerationOptions = GenerationOptions(),
    ) -> dict[str, Any]:
        """Return an object that validates against the JSON Schema."""


@runtime_checkable
class Cache(Protocol):
    """Answers to earlier queries. The caller serialises the value."""

    def version(self, namespace: Namespace) -> str:
        """Return the current version of the namespace. Read it before retrieval."""

    def get(self, namespace: Namespace, kind: str, query: str) -> str | None:
        """Return the value of this kind stored for this query or an equivalent one, else None."""

    def put(self, namespace: Namespace, kind: str, query: str, value: str, *, version: str) -> None:
        """Store the value. It is never returned if the namespace has changed version."""

    def drop(self, namespace: Namespace) -> None:
        """Forget every entry of the namespace, of every kind, and start a new version."""


@runtime_checkable
class TokenCounter(Protocol):
    """Counts tokens the way the active embedder does."""

    def count(self, text: str) -> int:
        """Return the number of tokens in the text."""


class AgenticRagError(Exception):
    """Base class. Raised directly when a backend rejects a request."""

    def __init__(self, message: str, *, backend: str) -> None:
        """Store the name of the backend that failed."""
        super().__init__(message)
        self.backend = backend

    def __reduce__(self) -> tuple[Any, ...]:
        """Let pickle pass the backend, which it cannot do for a keyword argument."""
        return partial(type(self), backend=self.backend), self.args, self.__dict__


class BackendUnavailable(AgenticRagError):
    """The backend cannot be reached or failed; a later retry may work."""


class IndexNotFound(AgenticRagError):
    """The namespace has never been written, or was dropped."""


class LlmDisabled(AgenticRagError):
    """The backend runs without a language model."""


class ConfigError(AgenticRagError):
    """The settings are invalid."""


class StructuredGenerationError(AgenticRagError):
    """The model did not produce JSON that validates against the schema."""

    def __init__(
        self, message: str, *, backend: str, errors: Sequence[str] = (), raw: str = ""
    ) -> None:
        """Store the validation errors and the last raw output."""
        super().__init__(message, backend=backend)
        self.errors = tuple(errors)
        self.raw = raw
```

Rules the conformance suite (#14) checks beyond the types:

- `replace`, `delete` and `drop` can be repeated with the same result. `delete` and `drop` of something absent do nothing.
- `replace` raises `ValueError` when a chunk belongs to another namespace or document, or when chunks and vectors differ in number.
- A namespace exists from its first `replace` until `drop`, even with no documents left. Searching it then returns an empty list.
- Lexical scores are comparable only within one result list, so fusion normalises them.

## Validation

Both sketches use only the ports. `fuse`, `mmr` and `CodeGraphStore` stand for code outside this ADR. The code above and below was checked together with `mypy --strict` against the types drafted for #10, and run on small in-memory fakes.

Indexing embeds first, then writes one document. A failed embedding leaves the old version in place, and a retry affects only that document:

```python
def index_document(
    namespace: str,
    doc_id: str,
    parents: Sequence[ParentChunk],
    chunks: Sequence[Chunk],
    embedder: Embedder,
    vectors: VectorStore,
    lexical: LexicalIndex,
    parent_store: ParentStore,
) -> None:
    embedded = embedder.embed_passages([chunk.text for chunk in chunks])
    parent_store.replace(namespace, doc_id, parents)
    vectors.replace(namespace, doc_id, chunks, embedded)
    lexical.replace(namespace, doc_id, chunks)
```

Academy's `unified_retrieval`, called with `await asyncio.to_thread(retriever.retrieve, ...)`:

```python
@dataclass
class HybridRetriever:
    embedder: Embedder
    vectors: VectorStore
    lexical: LexicalIndex
    parents: ParentStore
    reranker: Reranker
    retrieve_k: int = 20
    top_k: int = 5

    def retrieve(
        self, namespace: str, question: str, retrieval_query: str
    ) -> tuple[list[str], list[ScoredChunk], list[str]]:
        warnings: list[str] = []
        dense: list[ScoredChunk] = []
        try:
            vector = self.embedder.embed_query(retrieval_query)
            dense = self.vectors.search(namespace, vector, self.retrieve_k)
        except (BackendUnavailable, IndexNotFound) as exc:
            warnings.append(f"dense search skipped: {exc.backend}: {exc}")
        lexical = self.lexical.search(namespace, question, self.retrieve_k)
        merged = fuse(dense, lexical, self.retrieve_k)

        ranked = self.reranker.rerank(question, merged)
        embedded = self.embedder.embed_passages([hit.chunk.text for hit in ranked])
        selected = mmr(ranked, embedded, self.top_k)

        found = self.parents.get_many(namespace, [hit.chunk.parent_id for hit in selected])
        context: list[str] = []
        for hit in selected:
            parent = found.pop(hit.chunk.parent_id, None)  # only the first sibling expands
            context.append(parent.text if parent else hit.chunk.text)
        return context, selected, warnings
```

The sketch handles only a dense search failure. The real retriever (E2) also has to degrade when MMR embedding or the lexical index fails.

A `CodeRetriever`, with the repository as namespace and each file as a document:

```python
@dataclass
class CodeRetriever:
    embedder: Embedder
    vectors: VectorStore
    lexical: LexicalIndex
    symbols: ParentStore
    reranker: Reranker
    graph: CodeGraphStore

    def retrieve(
        self,
        repo: str,
        query: str,
        k: int,
        depth: int = 1,
        files: AbstractSet[str] | None = None,
    ) -> tuple[list[ScoredChunk], list[ParentChunk]]:
        vector = self.embedder.embed_query(query)
        dense = self.vectors.search(repo, vector, 4 * k, doc_ids=files)
        lexical = self.lexical.search(repo, query, 4 * k, doc_ids=files)
        hits = self.reranker.rerank(query, fuse(dense, lexical, 4 * k))[:k]

        seeds = dict.fromkeys(hit.chunk.parent_id for hit in hits)
        related = dict.fromkeys(
            symbol
            for seed in seeds
            for symbol in self.graph.neighbors(seed, {"calls", "defines"}, depth)
            if symbol not in seeds
        )
        return hits, list(self.symbols.get_many(repo, list(related)).values())
```

`ParentStore` holds one record per symbol, so a graph neighbour is fetched by its symbol id and no other port is needed for its text. The graph itself needs `CodeGraphStore` (#35).

## Consequences

- One document can be deleted or reindexed without affecting the rest of its namespace, in every store.
- Each waiting call holds a thread. A server should run the engine in its own bounded thread pool, so that a queue of LLM calls cannot starve other endpoints. An async facade can be added later without changing the ports.
- The current QVAC HTTP contract cannot implement these ports. Besides the `DELETE` routes of ADR-0003, the worker ported in E3 needs a route to embed texts, one to store and one to search vectors, and generation routes that accept messages and return 503 when the LLM is disabled.
- `ragSearch` in the SDK version Academy locks (0.23.0) accepts only text. Its score is 0.7 × cosine + 0.3 × keyword match, so a store that returns pure cosine will rank differently from Academy, and E3 has to measure that. The `@qvac/rag` 0.12 documentation describes search by vector with a document filter. If the worker cannot adopt it, the `qvac` adapter provides only `Embedder` and `LLM`, and Academy uses the vector store chosen in E3.
- `Chunk` and `ParentChunk` (#10) have no symbol or line range, which the code anchors in #12 need. The `CodeRetriever` sketch also uses the symbol itself as a chunk's parent, while spec §6 uses the enclosing scope. Issue #16 has to settle both.
- `Cache` entries become stale when a document changes. ADR-0009 replaced the first signature of this port and makes the ingestion pipeline drop the namespace.
- This ADR replaces the indicative table in spec §5.1. Issues #11 and #14 follow the names used here.
