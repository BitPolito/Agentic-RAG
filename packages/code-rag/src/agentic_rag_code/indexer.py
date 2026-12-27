"""Keeps the index of a repository up to date."""

import hashlib
from collections.abc import Callable, Iterable, Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TypeAlias

from agentic_rag.ports import (
    Cache,
    Embedder,
    LexicalIndex,
    ParentStore,
    TokenCounter,
    VectorStore,
)
from agentic_rag.types import IngestResult, Namespace
from pydantic import TypeAdapter

from agentic_rag_code.chunking import chunk_file
from agentic_rag_code.files import list_files, read_source
from agentic_rag_code.graph import build_graph
from agentic_rag_code.parsers import python, typescript
from agentic_rag_code.ports import CodeGraphStore
from agentic_rag_code.types import FileSymbols
from agentic_rag_code.typescript_modules import SETTINGS

_Language: TypeAlias = tuple[
    Callable[[str, str], FileSymbols],  # extract
    Callable[[str], Mapping[int, int]],  # statement_lines
]

LANGUAGES: Mapping[str, _Language] = {
    ".py": (python.extract, python.statement_lines),
    ".ts": (typescript.extract, typescript.statement_lines),
    ".tsx": (typescript.extract, typescript.statement_lines),
}

# In the record of a file while its stores are being written.
_INCOMPLETE = ""


@dataclass(frozen=True)
class IndexReport:
    """What one run did.

    Attributes:
        files: Files in the index.
        written: Files that were new or changed.
        removed: Files that are no longer in the index.
        symbols: Nodes of the graph.
        edges: Edges of the graph, `unresolved` included.
        cut: Files with statements over the limit of a chunk, which are in several chunks.
        warnings: What was left out, and files with syntax errors.
    """

    files: int
    written: int
    removed: int
    symbols: int
    edges: int
    unresolved: int
    cut: int
    warnings: list[str]


@dataclass(frozen=True)
class RepositoryIndexer:
    """Writes a repository to the stores.

    Attributes:
        dense: Leave it out to search by words only.
        token_counter: It must count like the embedder.
        max_tokens: Longest chunk, at most what the embedder accepts.
        record: A fingerprint for each path in the stores. Keep it as long as the stores, one
            for each namespace: the stores cannot list their files. A different model with
            vectors of the same length is not noticed, so give it a new namespace.
        cache: Answers made from the repository. Every complete run drops them.
    """

    lexical_index: LexicalIndex
    parent_store: ParentStore
    graph_store: CodeGraphStore
    token_counter: TokenCounter
    max_tokens: int
    record: MutableMapping[str, str]
    dense: tuple[Embedder, VectorStore] | None = None
    cache: Cache | None = None

    def index(self, root: Path, namespace: Namespace) -> IndexReport:
        """Make the namespace match the files of the repository, which also names its symbols.

        Text and vectors are written only for the files that changed. The graph is written for
        every file, because a change in one can give a new meaning to the names in another.

        A file that cannot be read is left out, with a warning. An error of a store stops the
        run. After that, or after an interruption, run it again: it continues from the files
        that are complete. Run one at a time for each namespace.

        Raises:
            ValueError: If the namespace is invalid, or if no file could be read. The index is
                untouched, so a wrong folder does not empty it.
            AgenticRagError: If a backend fails.
        """
        TypeAdapter(Namespace).validate_python(namespace)
        paths, warnings = list_files(root, LANGUAGES)
        sources: dict[str, str] = {}
        files: list[FileSymbols] = []
        cuts: dict[str, Mapping[int, int]] = {}
        for path in paths:
            extract, statement_lines = LANGUAGES[PurePosixPath(path).suffix]
            try:
                path.encode()  # a name that is not UTF-8 cannot be an id
                source = read_source(root / path)
                file = extract(path, source)
                cuts[path] = statement_lines(source)
            except (OSError, ValueError, RecursionError) as error:
                warnings.append(f"{path}: skipped, {error}")
                continue
            if file.has_errors:
                warnings.append(f"{path}: it has syntax errors, some symbols may be missing")
            sources[path] = source
            files.append(file)
        if not files:
            raise ValueError("\n".join([f"no source file to index in {root}", *warnings]))

        graph = build_graph(namespace, files, self._settings(root, sources, warnings))
        gone = [path for path in self.record if path not in sources]
        for path in gone:
            self._remove(namespace, path)
        written = cut = 0
        for file in files:
            chunked = chunk_file(
                file,
                sources[file.path],
                cuts[file.path],
                repo=namespace,
                namespace=namespace,
                counter=self.token_counter,
                max_tokens=self.max_tokens,
            )
            cut += bool(chunked.warnings)
            written += self._write(namespace, chunked)
            self.graph_store.replace(namespace, file.path, *graph[file.path])
        # Also when nothing was written: the run before may have stopped before this line.
        if self.cache:
            self.cache.drop(namespace)

        edges = [edge for _, edges in graph.values() for edge in edges]
        return IndexReport(
            files=len(files),
            written=written,
            removed=len(gone),
            symbols=sum(len(symbols) for symbols, _ in graph.values()),
            edges=len(edges),
            unresolved=sum(edge.unresolved for edge in edges),
            cut=cut,
            warnings=warnings,
        )

    def _settings(self, root: Path, sources: Iterable[str], warnings: list[str]) -> dict[str, str]:
        """Read the files that tell where TypeScript modules are."""
        if not any(path.endswith((".ts", ".tsx")) for path in sources):
            return {}
        settings = {}
        for path in filter(SETTINGS.search, list_files(root, {".json"})[0]):
            try:
                settings[path] = read_source(root / path)
            except (OSError, ValueError) as error:
                warnings.append(f"{path}: skipped, {error}")
        return settings

    def _write(self, namespace: Namespace, chunked: IngestResult) -> bool:
        """Write the text and vectors of a file, unless the stores already have them."""
        path, chunks = chunked.doc_id, chunked.chunks
        # Made from the chunks and not from the file, so that a new limit or a new version of
        # the chunker writes them again.
        dimension = self.dense[0].dimension if self.dense else None
        fingerprint = hashlib.sha256(f"{dimension}{chunked.model_dump_json()}".encode()).hexdigest()
        if self.record.get(path) == fingerprint:
            return False
        vectors = (
            self.dense[0].embed_passages([chunk.text for chunk in chunks]) if self.dense else []
        )

        # The order of IngestPipeline: the chunks that are found always match their parents.
        self.record[path] = _INCOMPLETE
        self._delete_text(namespace, path)
        self.parent_store.replace(namespace, path, chunked.parents)
        if self.dense:
            self.dense[1].replace(namespace, path, chunks, vectors)
        self.lexical_index.replace(namespace, path, chunks)
        self.record[path] = fingerprint
        return True

    def _remove(self, namespace: Namespace, path: str) -> None:
        self.record[path] = _INCOMPLETE
        self._delete_text(namespace, path)
        self.graph_store.delete(namespace, path)
        del self.record[path]

    def _delete_text(self, namespace: Namespace, path: str) -> None:
        if self.dense:
            self.dense[1].delete(namespace, path)
        self.lexical_index.delete(namespace, path)
        self.parent_store.delete(namespace, path)
