"""BM25 index saved as JSON, with one file per document."""

import hashlib
import os
import shutil
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TypeAlias
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from agentic_rag.adapters._documents import check_owner
from agentic_rag.adapters.lexical.bm25 import BM25Index, SynonymMap, Tokenizer, count_words
from agentic_rag.adapters.lexical.tokenizer import tokenize
from agentic_rag.errors import AgenticRagError, BackendUnavailable, IndexNotFound
from agentic_rag.types import Chunk, Namespace

_NAMESPACE = TypeAdapter(Namespace)
_CHUNKS = TypeAdapter(list[Chunk])

_Records: TypeAlias = list[tuple[Chunk, Counter[str]]]
_Version: TypeAlias = tuple[int, int, int]


class JsonBM25Index(BM25Index):
    """BM25 index that survives a restart.

    The files hold the chunks and not their words, so another tokenizer reads them too. A
    search first reads the files that changed, so several processes can share the directory.
    """

    # shortcut: the first search splits every text again, about 0.2 s for a book of 900 chunks.
    # Save the word counts, with the version of the tokenizer, if that gets slow.

    def __init__(
        self,
        directory: Path,
        synonyms: SynonymMap | None = None,
        tokenizer: Tokenizer = tokenize,
    ) -> None:
        """Use this directory, which is created by the first `replace`."""
        super().__init__(synonyms, tokenizer)
        self._directory = directory
        self._loaded: dict[Namespace, dict[str, tuple[_Version, _Records]]] = {}

    def replace(self, namespace: Namespace, doc_id: str, chunks: Sequence[Chunk]) -> None:
        """Make these the only chunks of the document."""
        check_owner(namespace, doc_id, chunks)
        path = self._path(namespace, doc_id)
        draft = path.with_suffix(f".{uuid4().hex}.tmp")
        with self._lock, _os_errors():
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with draft.open("wb") as file:
                    file.write(_CHUNKS.dump_json(list(chunks)))
                    file.flush()
                    os.fsync(file.fileno())
                # The file is always the old version or the new one, never a part of it.
                draft.replace(path)
            finally:
                draft.unlink(missing_ok=True)

    def delete(self, namespace: Namespace, doc_id: str) -> None:
        """Remove every chunk of one document."""
        with self._lock, _os_errors():
            self._path(namespace, doc_id).unlink(missing_ok=True)

    def drop(self, namespace: Namespace) -> None:
        """Remove the namespace and everything in it."""
        folder = self._folder(namespace)
        with self._lock, _os_errors():
            if folder.exists():
                # Renaming is one step: a crash never leaves half of a namespace.
                folder.rename(self._directory / f".dropped-{uuid4().hex}")
            for dropped in self._directory.glob(".dropped-*"):
                shutil.rmtree(dropped, ignore_errors=True)

    def _read(self, namespace: Namespace) -> _Records:
        folder = self._folder(namespace)
        with self._lock, _os_errors():
            before = self._loaded.pop(namespace, {})
            if not folder.exists():
                raise IndexNotFound(f"namespace {namespace!r} does not exist", backend=self.backend)
            now: dict[str, tuple[_Version, _Records]] = {}
            for path in folder.glob("*.json"):
                try:
                    stat = path.stat()
                    version = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
                    known = before.get(path.name)
                    if known and known[0] == version:
                        now[path.name] = known
                    else:
                        now[path.name] = (version, self._load(path))
                except FileNotFoundError:  # deleted by another process
                    continue
            self._loaded[namespace] = now
            return [record for _, records in now.values() for record in records]

    def _load(self, path: Path) -> _Records:
        try:
            return count_words(_CHUNKS.validate_json(path.read_bytes()), self._tokenize)
        except ValidationError as error:
            raise AgenticRagError(
                f"{path} is damaged, ingest its document again", backend=self.backend
            ) from error

    def _folder(self, namespace: Namespace) -> Path:
        # Without this check, dropping ".." would delete the files of others.
        return self._directory / _NAMESPACE.validate_python(namespace)

    def _path(self, namespace: Namespace, doc_id: str) -> Path:
        name = hashlib.sha256(doc_id.encode()).hexdigest()
        return self._folder(namespace) / f"{name}.json"


@contextmanager
def _os_errors() -> Iterator[None]:
    try:
        yield
    except OSError as error:
        raise BackendUnavailable(str(error), backend=BM25Index.backend) from error
