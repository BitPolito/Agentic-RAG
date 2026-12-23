"""Ingestion of one file: parsing, cleaning, chunking, embedding and indexing."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import cast

from pydantic import TypeAdapter

from agentic_rag.ingest.chunking.parent_child import ChunkedDocument
from agentic_rag.ingest.parsers.registry import ParserRegistry
from agentic_rag.ingest.sections import build_section_tree
from agentic_rag.ports import (
    Cache,
    Embedder,
    LexicalIndex,
    ParentStore,
    TokenCounter,
    VectorStore,
)
from agentic_rag.types import Document, IngestResult, Namespace


class IngestStage(StrEnum):
    """Steps of an ingestion, in order."""

    PARSING = "parsing"
    CLEANING = "cleaning"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    DONE = "done"


@dataclass(frozen=True)
class IngestEvent:
    """A stage that is about to start, or `done` once the document is in every store."""

    stage: IngestStage
    namespace: Namespace
    doc_id: str


@dataclass(frozen=True)
class IngestPipeline:
    """Turns files into searchable chunks.

    Attributes:
        cleaner: Such as `clean_document`, with its rules bound by `functools.partial`.
        chunker: Such as `chunk_document`, with its config bound by `functools.partial`. The text
            of a chunk must be a part of the text of its parent: `HybridRetriever` takes any other
            parent for one of another version, and does not show it.
        token_counter: Passed to the chunker. It must count like the embedder.
        on_event: Called in the thread that ingests. An exception it raises stops the
            ingestion like any other error.
        cache: Answers made from the documents. They are dropped when a document changes.
    """

    parsers: ParserRegistry
    cleaner: Callable[[Document], Document]
    chunker: Callable[[Document, TokenCounter], ChunkedDocument]
    embedder: Embedder
    vector_store: VectorStore
    lexical_index: LexicalIndex
    parent_store: ParentStore
    token_counter: TokenCounter
    on_event: Callable[[IngestEvent], None] | None = None
    cache: Cache | None = None

    def ingest(self, path: Path, namespace: Namespace, doc_id: str) -> IngestResult:
        """Index a file, replacing any earlier version of the document.

        A file without text replaces it too, and the result has a warning.

        The caller runs one ingestion of a document at a time, and does not delete the document
        meanwhile. The stores are written one after the other, without a lock, so two versions
        written together can mix: a chunk of one is then shown with the text of the other.
        Different documents can be ingested at the same time.

        Every error is raised. Until the `indexing` event the stores are untouched. After it
        the document can be missing from some of them, but the chunks that are found match
        their parents. Ingest it again to complete it, or delete it. If only the cache fails,
        the document is complete but old answers may remain: ingest it again as well.

        Raises:
            UnsupportedFormat: If no parser is registered for the file's extension.
            UnreadableDocument: If the file is corrupt, password-protected or over a limit.
            ValueError: If the namespace is invalid.
            AgenticRagError: If a backend fails.
        """
        TypeAdapter(Namespace).validate_python(namespace)
        parser = self.parsers.for_path(path)

        def emit(stage: IngestStage) -> None:
            if self.on_event:
                self.on_event(IngestEvent(stage, namespace, doc_id))

        emit(IngestStage.PARSING)
        document = parser.parse(path).model_copy(update={"id": doc_id, "namespace": namespace})
        emit(IngestStage.CLEANING)
        document = self.cleaner(document)
        emit(IngestStage.CHUNKING)
        chunked = self.chunker(document, self.token_counter)
        chunks = chunked.chunks
        emit(IngestStage.EMBEDDING)
        vectors = self.embedder.embed_passages([chunk.text for chunk in chunks])

        emit(IngestStage.INDEXING)
        # Ids are positions, so an old chunk would find the wrong text among the new parents.
        self._delete(namespace, doc_id)
        self.parent_store.replace(namespace, doc_id, chunked.parents)
        self.vector_store.replace(namespace, doc_id, chunks, vectors)
        self.lexical_index.replace(namespace, doc_id, chunks)
        self._drop_answers(namespace)

        warnings = [*cast("list[str]", document.metadata.get("warnings", [])), *chunked.warnings]
        if not chunks:
            warnings.append("the document has no searchable text")
        result = IngestResult(
            doc_id=doc_id,
            parents=chunked.parents,
            chunks=chunks,
            section_tree=build_section_tree(doc_id, chunked.sections),
            stats={
                "parents": len(chunked.parents),
                "chunks": len(chunks),
                "tokens": sum(chunk.token_count for chunk in chunks),
            },
            warnings=warnings,
        )
        emit(IngestStage.DONE)
        return result

    def delete(self, namespace: Namespace, doc_id: str) -> None:
        """Remove a document from every store. Safe to repeat, also after an error."""
        self._delete(namespace, doc_id)
        self._drop_answers(namespace)

    def _delete(self, namespace: Namespace, doc_id: str) -> None:
        # Parents go last, so that the chunks still found can be expanded.
        self.vector_store.delete(namespace, doc_id)
        self.lexical_index.delete(namespace, doc_id)
        self.parent_store.delete(namespace, doc_id)

    def _drop_answers(self, namespace: Namespace) -> None:
        # Only after the last write: an answer made from the old documents must not be stored
        # under the new version.
        if self.cache:
            self.cache.drop(namespace)
