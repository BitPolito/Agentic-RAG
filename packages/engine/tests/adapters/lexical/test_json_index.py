import shutil
import signal
import subprocess
import sys
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path

import pytest
from agentic_rag.adapters.lexical.bm25 import BM25Index
from agentic_rag.adapters.lexical.json_index import JsonBM25Index
from agentic_rag.errors import AgenticRagError, BackendUnavailable, IndexNotFound
from agentic_rag.ports import LexicalIndex
from agentic_rag.testing.conformance import (
    DOC,
    NAMESPACE,
    OTHER_DOC,
    LexicalIndexConformance,
    make_chunk,
)
from agentic_rag.types import BlockKind, Chunk, ScoredChunk


class Reloaded:
    """Opens the index again for every call, as after a restart."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def replace(self, namespace: str, doc_id: str, chunks: Sequence[Chunk]) -> None:
        JsonBM25Index(self.directory).replace(namespace, doc_id, chunks)

    def search(
        self, namespace: str, query: str, k: int, *, doc_ids: AbstractSet[str] | None = None
    ) -> list[ScoredChunk]:
        return JsonBM25Index(self.directory).search(namespace, query, k, doc_ids=doc_ids)

    def delete(self, namespace: str, doc_id: str) -> None:
        JsonBM25Index(self.directory).delete(namespace, doc_id)

    def drop(self, namespace: str) -> None:
        JsonBM25Index(self.directory).drop(namespace)


class TestJsonBM25Index(LexicalIndexConformance):
    @pytest.fixture(params=[JsonBM25Index, Reloaded])
    def store(self, request: pytest.FixtureRequest, tmp_path: Path) -> LexicalIndex:
        store: LexicalIndex = request.param(tmp_path / "index")
        return store


def found(index: LexicalIndex, query: str = "key") -> list[str]:
    return [hit.chunk.id for hit in index.search(NAMESPACE, query, 10)]


def test_scores_after_a_reload_are_the_same(tmp_path: Path) -> None:
    chunks = [make_chunk("c1", "an unspent output"), make_chunk("c2", "Chiavi \u00e8 \u9375 utxo")]
    memory, saved = BM25Index({"utxo": ["unspent"]}), JsonBM25Index(tmp_path)
    memory.replace(NAMESPACE, DOC, chunks)
    saved.replace(NAMESPACE, DOC, chunks)
    reloaded = JsonBM25Index(tmp_path, {"utxo": ["unspent"]})
    assert reloaded.search(NAMESPACE, "utxo", 5) == memory.search(NAMESPACE, "utxo", 5)


def test_an_index_saved_before_chunks_had_lines_still_loads(tmp_path: Path) -> None:
    saved = Path(__file__).parent / "index_before_lines.json"  # written by commit d5a31f6
    folder = tmp_path / "notes"
    folder.mkdir()
    # The name is the SHA-256 of the document id, "keys.pdf".
    name = "b4e7c5dbcd58be4d5104df370d68943d7547ce455331d75c4d4a9316d2f916f5.json"
    shutil.copy(saved, folder / name)

    index = JsonBM25Index(tmp_path)
    [hit] = index.search("notes", "private key", 5)
    assert hit.chunk == Chunk(
        id="keys.pdf_p0000_c0000",
        parent_id="keys.pdf_p0000",
        doc_id="keys.pdf",
        namespace="notes",
        text="A private key is a number.",
        kind=BlockKind.PARAGRAPH,
        section="Keys",
        page=3,
        token_count=7,
    )
    index.delete("notes", "keys.pdf")
    assert index.search("notes", "private key", 5) == []


def test_an_open_index_sees_what_another_process_writes(tmp_path: Path) -> None:
    reader, writer = JsonBM25Index(tmp_path), JsonBM25Index(tmp_path)
    writer.replace(NAMESPACE, DOC, [make_chunk("c1")])
    assert found(reader) == ["c1"]
    writer.replace(NAMESPACE, DOC, [make_chunk("c2")])
    assert found(reader) == ["c2"]
    writer.delete(NAMESPACE, DOC)
    assert found(reader) == []
    writer.drop(NAMESPACE)
    with pytest.raises(IndexNotFound):
        found(reader)


def test_a_change_touches_only_the_file_of_its_document(tmp_path: Path) -> None:
    index = JsonBM25Index(tmp_path)
    index.replace(NAMESPACE, OTHER_DOC, [make_chunk("c1", doc_id=OTHER_DOC)])
    (other,) = (path for path in tmp_path.rglob("*") if path.is_file())
    before = other.stat()
    index.replace(NAMESPACE, DOC, [make_chunk("c2")])
    index.replace(NAMESPACE, DOC, [make_chunk("c3")])
    index.delete(NAMESPACE, DOC)
    after = other.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == [other]


def test_unchanged_documents_are_read_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = JsonBM25Index(tmp_path)
    index.replace(NAMESPACE, DOC, [make_chunk("c1")])
    assert found(index) == ["c1"]

    def refuse(path: Path) -> bytes:
        raise AssertionError("read again")

    monkeypatch.setattr(Path, "read_bytes", refuse)
    assert found(index) == ["c1"]


KILLED_WHILE_SAVING = """
import os, signal, sys
from pathlib import Path
from agentic_rag.adapters.lexical.json_index import JsonBM25Index
from agentic_rag.testing.conformance import DOC, NAMESPACE, make_chunk

os.fsync = lambda file: os.kill(os.getpid(), signal.SIGKILL)
JsonBM25Index(Path(sys.argv[1])).replace(NAMESPACE, DOC, [make_chunk("new")])
"""


def test_a_process_killed_while_saving_leaves_the_old_version(tmp_path: Path) -> None:
    index = JsonBM25Index(tmp_path)
    index.replace(NAMESPACE, DOC, [make_chunk("old")])
    done = subprocess.run([sys.executable, "-c", KILLED_WHILE_SAVING, str(tmp_path)], check=False)
    assert done.returncode == -signal.SIGKILL
    assert found(JsonBM25Index(tmp_path)) == ["old"]
    index.replace(NAMESPACE, DOC, [make_chunk("new")])
    assert found(JsonBM25Index(tmp_path)) == ["new"]


def test_a_full_disk_is_an_outage_and_leaves_the_old_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = JsonBM25Index(tmp_path)
    index.replace(NAMESPACE, DOC, [make_chunk("old")])

    def full(file: int) -> None:
        raise OSError("no space left on device")

    monkeypatch.setattr("os.fsync", full)
    with pytest.raises(BackendUnavailable, match="no space left"):
        index.replace(NAMESPACE, DOC, [make_chunk("new")])
    assert found(index) == ["old"]
    assert len([path for path in tmp_path.rglob("*") if path.is_file()]) == 1


def test_a_new_tokenizer_applies_to_the_files_of_an_older_one(tmp_path: Path) -> None:
    def singular(text: str) -> list[str]:
        return [word.rstrip("s") for word in text.split()]

    JsonBM25Index(tmp_path).replace(NAMESPACE, DOC, [make_chunk("c1", "wallets")])
    assert found(JsonBM25Index(tmp_path), "wallet") == []
    assert found(JsonBM25Index(tmp_path, tokenizer=singular), "wallet") == ["c1"]
    assert found(JsonBM25Index(tmp_path), "wallet") == []


@pytest.mark.parametrize("content", [b"", b'[{"id": "c1"}]', b"\x00\xff"])
def test_a_damaged_file_is_an_error_until_the_document_is_ingested_again(
    tmp_path: Path, content: bytes
) -> None:
    index = JsonBM25Index(tmp_path)
    index.replace(NAMESPACE, DOC, [make_chunk("c1")])
    (file,) = tmp_path.rglob("*.json")
    file.write_bytes(content)
    with pytest.raises(AgenticRagError, match=file.name):
        found(index)
    index.replace(NAMESPACE, DOC, [make_chunk("c2")])
    assert found(index) == ["c2"]


@pytest.mark.parametrize("namespace", ["..", "", "a/b", "/tmp", "."])
def test_a_namespace_cannot_leave_the_directory(tmp_path: Path, namespace: str) -> None:
    index = JsonBM25Index(tmp_path / "index")
    index.replace(NAMESPACE, DOC, [make_chunk("c1")])
    with pytest.raises(ValueError):
        index.drop(namespace)
    with pytest.raises(ValueError):
        index.replace(namespace, DOC, [])
    assert found(index) == ["c1"]


def test_what_a_killed_drop_leaves_behind_is_cleaned(tmp_path: Path) -> None:
    index = JsonBM25Index(tmp_path)
    left = tmp_path / ".dropped-1"
    left.mkdir()
    (left / "old.json").write_text("[]")
    index.replace(NAMESPACE, DOC, [make_chunk("c1")])
    index.drop(NAMESPACE)
    assert list(tmp_path.iterdir()) == []
