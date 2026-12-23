import json
import math
import re
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from agentic_rag.adapters.memory import (
    DictCache,
    HashEmbedder,
    InMemoryLexicalIndex,
    InMemoryParentStore,
    InMemoryVectorStore,
    WhitespaceTokenCounter,
)
from agentic_rag.config import ChunkingConfig
from agentic_rag.errors import BackendUnavailable
from agentic_rag.ingest.chunking.parent_child import chunk_document
from agentic_rag.ingest.clean.boilerplate import clean_document
from agentic_rag.ingest.parsers.base import UNASSIGNED_NAMESPACE, UnreadableDocument
from agentic_rag.ingest.parsers.docx import DocxParser
from agentic_rag.ingest.parsers.registry import ParserRegistry, UnsupportedFormat
from agentic_rag.ingest.pipeline import IngestEvent, IngestPipeline
from agentic_rag.types import Block, BlockKind, Chunk, Document

CORPUS = Path(__file__).parents[4] / "data" / "corpora" / "mastering-bitcoin"
PARITY = json.loads(
    (Path(__file__).parents[1] / "data" / "academy_parity.json").read_text(encoding="utf-8")
)["files"]
STAGES = ["parsing", "cleaning", "chunking", "embedding", "indexing", "done"]


class MarkdownParser:
    """Reads a file as one page of Markdown."""

    def parse(self, path: Path) -> Document:
        text = path.read_text(encoding="utf-8")
        if text == "corrupt":
            raise UnreadableDocument(path.name)
        return Document(
            id=path.name,
            namespace=UNASSIGNED_NAMESPACE,
            source_name=path.name,
            mime_type="text/markdown",
            blocks=[Block(kind=BlockKind.PARAGRAPH, text=text, page=1)] if text else [],
            metadata={"warnings": ["a warning of the parser"]},
        )


@dataclass
class Setup:
    """A pipeline on the fakes, its stores and the events it sent."""

    folder: Path
    vectors: InMemoryVectorStore = field(default_factory=InMemoryVectorStore)
    lexical: InMemoryLexicalIndex = field(default_factory=InMemoryLexicalIndex)
    parents: InMemoryParentStore = field(default_factory=InMemoryParentStore)
    events: list[IngestEvent] = field(default_factory=list)
    cache: DictCache = field(default_factory=DictCache)

    def __post_init__(self) -> None:
        parsers = ParserRegistry()
        parsers.register(".md", MarkdownParser())
        parsers.register(".docx", DocxParser())
        self.pipeline = IngestPipeline(
            parsers=parsers,
            cleaner=clean_document,
            chunker=partial(chunk_document, config=ChunkingConfig()),
            embedder=HashEmbedder(),
            vector_store=self.vectors,
            lexical_index=self.lexical,
            parent_store=self.parents,
            token_counter=WhitespaceTokenCounter(),
            on_event=self.events.append,
            cache=self.cache,
        )

    def write(self, text: str, name: str = "file.md") -> Path:
        path = self.folder / name
        path.write_text(text, encoding="utf-8")
        return path

    def dense(self, namespace: str = "n") -> list[Chunk]:
        hits = self.vectors.search(namespace, HashEmbedder().embed_query("bitcoin"), 100)
        return sorted((hit.chunk for hit in hits), key=lambda chunk: chunk.id)

    def sparse(self, namespace: str = "n") -> list[Chunk]:
        hits = self.lexical.search(namespace, "bitcoin", 100)
        return sorted((hit.chunk for hit in hits), key=lambda chunk: chunk.id)

    def stages(self) -> list[str]:
        return [event.stage.value for event in self.events]


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    return Setup(tmp_path)


def section(title: str, sentences: int = 3) -> str:
    """Build a section in which every sentence contains its title and "bitcoin"."""
    sentence = f"{title} is a word about bitcoin that has enough other words around it. "
    return f"# {title}\n\n{sentence * sentences}\n\n"


def test_a_file_becomes_searchable(setup: Setup) -> None:
    path = setup.write(section("Mining", 30) + section("Wallets") + "# Notes\n\nToo short.")
    result = setup.pipeline.ingest(path, "n", "doc")

    assert result.doc_id == "doc"
    assert len(result.chunks) > len(result.parents) == 2
    assert setup.dense() == setup.sparse() == result.chunks
    hit = setup.lexical.search("n", "wallets", 1)[0].chunk
    assert (hit.doc_id, hit.namespace, hit.section, hit.page) == ("doc", "n", "Wallets", 1)
    assert setup.parents.get_many("n", [parent.id for parent in result.parents]) == {
        parent.id: parent for parent in result.parents
    }
    assert "Wallets is a word" in setup.parents.get_many("n", [hit.parent_id])[hit.parent_id].text

    assert [(node.id, node.parent_ids) for node in result.section_tree] == [
        ("doc/mining", ["doc_p0000"]),
        ("doc/wallets", ["doc_p0001"]),
        ("doc/notes", []),
    ]
    assert result.stats == {
        "parents": 2,
        "chunks": len(result.chunks),
        "tokens": sum(len(chunk.text.split()) for chunk in result.chunks),
    }
    assert result.warnings == [
        "a warning of the parser",
        "dropped text that is too short to index (1): '# Notes\\n\\nToo short.'",
    ]


def test_every_stage_sends_an_event_that_names_the_document(setup: Setup) -> None:
    setup.pipeline.ingest(setup.write(section("Mining")), "n", "doc")

    assert setup.stages() == STAGES
    assert {(event.namespace, event.doc_id) for event in setup.events} == {("n", "doc")}


def test_events_are_optional(setup: Setup) -> None:
    pipeline = replace(setup.pipeline, on_event=None)

    assert pipeline.ingest(setup.write(section("Mining")), "n", "doc").chunks


def test_the_cleaner_runs_before_the_chunker(setup: Setup) -> None:
    def cleaner(document: Document) -> Document:
        blocks = [
            block.model_copy(update={"text": block.text.replace("Mining", "Hashing")})
            for block in document.blocks
        ]
        return document.model_copy(update={"blocks": blocks})

    result = replace(setup.pipeline, cleaner=cleaner).ingest(
        setup.write(section("Mining")), "n", "doc"
    )

    assert [chunk.section for chunk in result.chunks] == ["Hashing"]


def test_ingesting_again_replaces_only_that_document(setup: Setup) -> None:
    other = setup.pipeline.ingest(setup.write(section("Other")), "n", "other")
    old = setup.pipeline.ingest(setup.write(section("Old") + section("Older")), "n", "doc")
    new = setup.pipeline.ingest(setup.write(section("New")), "n", "doc")

    assert setup.dense() == setup.sparse() == new.chunks + other.chunks
    assert setup.parents.get_many("n", [parent.id for parent in old.parents]) == {
        parent.id: parent for parent in new.parents
    }


def test_delete_empties_every_store(setup: Setup) -> None:
    kept = setup.pipeline.ingest(setup.write(section("Kept")), "other", "doc")
    result = setup.pipeline.ingest(setup.write(section("Mining")), "n", "doc")
    ids = [parent.id for parent in result.parents]

    setup.pipeline.delete("n", "doc")
    setup.pipeline.delete("n", "doc")
    setup.pipeline.delete("never-written", "doc")

    assert setup.dense() == setup.sparse() == []
    assert setup.parents.get_many("n", ids) == {}
    assert setup.dense("other") == setup.sparse("other") == kept.chunks
    assert list(setup.parents.get_many("other", ids)) == ids


@pytest.mark.parametrize("text", ["", "Too short."])
def test_a_file_without_searchable_text_replaces_the_old_version(setup: Setup, text: str) -> None:
    setup.pipeline.ingest(setup.write(section("Mining")), "n", "doc")
    setup.events.clear()
    result = setup.pipeline.ingest(setup.write(text), "n", "doc")

    assert (result.parents, result.chunks, result.section_tree) == ([], [], [])
    assert result.warnings[-1] == "the document has no searchable text"
    assert setup.stages() == STAGES
    assert setup.dense() == setup.sparse() == []
    assert setup.parents.get_many("n", ["doc_p0000"]) == {}


def test_bad_input_is_an_error_before_anything_starts(setup: Setup) -> None:
    with pytest.raises(UnsupportedFormat, match=r"file\.odt: unsupported"):
        setup.pipeline.ingest(setup.write("text", "file.odt"), "n", "doc")
    with pytest.raises(ValueError, match="should match pattern"):
        setup.pipeline.ingest(setup.write(""), "Not a slug", "doc")

    assert setup.events == []


def fail(*args: object) -> Any:
    raise BackendUnavailable("down", backend="test")


def test_an_error_before_indexing_leaves_the_old_version(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = setup.pipeline.ingest(setup.write(section("Old")), "n", "doc")

    with pytest.raises(UnreadableDocument):
        setup.pipeline.ingest(setup.write("corrupt"), "n", "doc")
    monkeypatch.setattr(HashEmbedder, "embed_passages", fail)
    setup.events.clear()
    with pytest.raises(BackendUnavailable):
        setup.pipeline.ingest(setup.write(section("New")), "n", "doc")

    assert setup.stages() == STAGES[:4]
    assert setup.dense() == setup.sparse() == old.chunks
    assert list(setup.parents.get_many("n", ["doc_p0000"]).values()) == old.parents


@pytest.mark.parametrize("method", ["delete", "replace"])
@pytest.mark.parametrize("store", ["vectors", "lexical", "parents"])
def test_an_error_while_indexing_never_mixes_versions(
    setup: Setup, monkeypatch: pytest.MonkeyPatch, store: str, method: str
) -> None:
    setup.pipeline.ingest(setup.write(section("Old") + section("Older")), "n", "doc")
    path = setup.write(section("New") + section("Newer"))
    setup.events.clear()

    with monkeypatch.context() as patch:
        patch.setattr(getattr(setup, store), method, fail)
        with pytest.raises(BackendUnavailable):
            setup.pipeline.ingest(path, "n", "doc")

    assert setup.stages() == STAGES[:5]
    for chunk in setup.dense() + setup.sparse():
        parent = setup.parents.get_many("n", [chunk.parent_id])[chunk.parent_id]
        assert chunk.text in parent.text

    result = setup.pipeline.ingest(path, "n", "doc")
    assert setup.dense() == setup.sparse() == result.chunks


@pytest.mark.parametrize("stage", STAGES)
def test_an_error_in_the_callback_stops_the_ingestion(setup: Setup, stage: str) -> None:
    def on_event(event: IngestEvent) -> None:
        if event.stage == stage:
            raise RuntimeError("the callback failed")

    old = setup.pipeline.ingest(setup.write(section("Old")), "n", "doc")
    with pytest.raises(RuntimeError, match="the callback failed"):
        replace(setup.pipeline, on_event=on_event).ingest(setup.write(section("New")), "n", "doc")

    # At "done" everything is written; before that nothing is.
    [chunk] = setup.dense()
    assert setup.sparse() == [chunk]
    assert (chunk == old.chunks[0]) is (stage != "done")


def test_answers_are_forgotten_after_the_last_write(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    found: list[tuple[int, int, int]] = []
    drop = setup.cache.drop

    def spy(namespace: str) -> None:
        parents = setup.parents.get_many("n", ["doc_p0000"])
        found.append((len(setup.dense()), len(setup.sparse()), len(parents)))
        drop(namespace)

    monkeypatch.setattr(setup.cache, "drop", spy)
    versions = [setup.cache.version("n")]
    for change in (
        lambda: setup.pipeline.ingest(setup.write(section("Mining")), "n", "doc"),
        lambda: setup.pipeline.delete("n", "doc"),
    ):
        other = setup.cache.version("other")
        change()
        versions.append(setup.cache.version("n"))
        assert setup.cache.version("other") == other

    assert len(set(versions)) == 3
    assert found == [(1, 1, 1), (0, 0, 0)]


def test_an_outage_of_the_cache_is_an_error_but_the_document_is_written(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = setup.write(section("Mining"))
    monkeypatch.setattr(setup.cache, "drop", fail)
    with pytest.raises(BackendUnavailable):
        setup.pipeline.ingest(path, "n", "doc")
    assert setup.stages() == STAGES[:5]
    assert len(setup.dense()) == len(setup.sparse()) == 1

    with pytest.raises(BackendUnavailable):
        setup.pipeline.delete("n", "doc")
    assert setup.dense() == setup.sparse() == []


class AcademyTokenEstimate:
    """Academy's `_estimate_tokens`: letters cost 1/6, digits 1/2, symbols 1, rounded up."""

    def count(self, text: str) -> int:
        letters = re.findall(r"[A-Za-z]+", text)
        digits = re.findall(r"\d+", text)
        symbols = re.findall(r"[^\sA-Za-z\d]", text)
        return (
            sum(math.ceil(len(run) / 6) for run in letters)
            + sum(math.ceil(len(run) / 2) for run in digits)
            + len(symbols)
        )


@pytest.mark.corpus
@pytest.mark.parametrize("name", PARITY)
def test_chunk_count_matches_academy_on_the_open_corpus(setup: Setup, name: str) -> None:
    path = CORPUS / name
    if not path.exists():
        pytest.skip(f"{path} is missing")
    pipeline = replace(
        setup.pipeline,
        token_counter=AcademyTokenEstimate(),
        embedder=HashEmbedder(max_tokens=ChunkingConfig().child_max_words),
    )

    result = pipeline.ingest(path, "mastering-bitcoin", "mb3e")
    # Academy drops texts under 25 words, and tables under 4, that the engine indexes.
    short = {
        parent.id
        for parent in result.parents
        if len(parent.text.split()) < (4 if parent.text.startswith("|") else 25)
    }
    chunks = sum(chunk.parent_id not in short for chunk in result.chunks)
    print(
        f"{name}: {chunks} chunks, Academy {PARITY[name]['chunks']}, "
        f"and {len(result.chunks) - chunks} from short texts"
    )

    assert chunks == pytest.approx(PARITY[name]["chunks"], rel=0.02)
