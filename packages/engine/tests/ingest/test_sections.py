"""Ported from Academy's test_section_tree.py, plus the section ids."""

import os
import subprocess
import sys
import time
from collections.abc import Iterator

import pytest
from agentic_rag.adapters.memory import WhitespaceTokenCounter
from agentic_rag.config import ChunkingConfig
from agentic_rag.ingest.chunking.parent_child import ChunkedDocument, Section, chunk_document
from agentic_rag.ingest.sections import build_section_tree, sections_from_parents
from agentic_rag.types import Block, BlockKind, Document, ParentChunk, SectionNode

TEXT = "Bitcoin transactions consume unspent outputs and create new ones. " * 12
PAGES = (
    f"{TEXT}\n\n# Chapter One\n\n{TEXT}",
    f"## Section 1.1\n\n{TEXT}\n\n### Detail 1.1.1\n\n{TEXT}",
    f"# Chapter Two\n\n{TEXT}",
)


def chunk(*pages: str, **settings: int) -> ChunkedDocument:
    document = Document(
        id="doc",
        namespace="n",
        source_name="doc.pdf",
        mime_type="application/pdf",
        blocks=[
            Block(kind=BlockKind.PARAGRAPH, text=text, page=number)
            for number, text in enumerate(pages, start=1)
        ],
    )
    return chunk_document(document, WhitespaceTokenCounter(), ChunkingConfig(**settings))


def section(title: str, level: int, page: int = 1, page_end: int | None = None) -> Section:
    return Section(title, level, page, page_end or page, [])


def walk(nodes: list[SectionNode]) -> Iterator[SectionNode]:
    for node in nodes:
        yield node
        yield from walk(node.children)


def ids(*sections: Section) -> list[str]:
    return [node.id for node in walk(build_section_tree("doc", sections))]


def test_the_chunker_lists_sections_with_levels_and_pages() -> None:
    assert [(s.title, s.level, s.page_start) for s in chunk(*PAGES).sections] == [
        ("", 1, 1),
        ("Chapter One", 1, 1),
        ("Section 1.1", 2, 2),
        ("Detail 1.1.1", 3, 2),
        ("Chapter Two", 1, 3),
    ]


def test_text_without_headings_is_one_untitled_section() -> None:
    result = chunk(TEXT)

    [only] = result.sections
    assert (only.title, only.level) == ("", 1)
    assert only.parent_ids == [parent.id for parent in result.parents]


def test_sections_nest_by_level() -> None:
    chapter_1, chapter_2 = build_section_tree(
        "doc",
        [
            section("Ch 1", 1, 1),
            section("Sec 1.1", 2, 2),
            section("Sub 1.1.1", 3, 3),
            section("Sec 1.2", 2, 4),
            section("Ch 2", 1, 5),
        ],
    )

    assert (chapter_1.title, chapter_2.title) == ("Ch 1", "Ch 2")
    assert [node.title for node in chapter_1.children] == ["Sec 1.1", "Sec 1.2"]
    assert [node.title for node in chapter_1.children[0].children] == ["Sub 1.1.1"]


def test_the_last_page_includes_the_subsections() -> None:
    chapter, _ = build_section_tree(
        "doc",
        [section("Ch 1", 1, 1), section("Sec", 2, 2), section("Sub", 3, 3, 9), section("B", 1, 10)],
    )

    assert (chapter.page_start, chapter.page_end) == (1, 9)
    assert chapter.children[0].page_end == 9


def test_a_skipped_level_nests_under_the_closest_section_above() -> None:
    [chapter] = build_section_tree("doc", [section("Ch", 1), section("Sub", 3), section("Sec", 2)])

    assert [node.title for node in chapter.children] == ["Sub", "Sec"]


def test_no_sections_give_an_empty_tree() -> None:
    assert build_section_tree("doc", []) == []


def test_every_parent_is_in_the_tree_once() -> None:
    result = chunk(*PAGES)
    tree = build_section_tree("doc", result.sections)

    assert [node.title for node in tree] == ["", "Chapter One", "Chapter Two"]
    assert (tree[1].page_start, tree[1].page_end) == (1, 2)
    assert [parent_id for node in walk(tree) for parent_id in node.parent_ids] == [
        parent.id for parent in result.parents
    ]


def test_a_document_without_pages_has_no_page_span() -> None:
    [node] = build_section_tree("doc", [Section("Intro", 1, None, None, [])])

    assert (node.page_start, node.page_end) == (None, None)


def test_ids_are_the_path_of_titles() -> None:
    assert ids(
        section("Mining", 1),
        section("Proof of Work: how?", 2),
        section("Summary", 2),
        section("Wallets", 1),
        section("Summary", 2),
        section("OP_RETURN", 2),
        section("L\u2019identita\u0300 digitale", 1),
        section("***", 1),
    ) == [
        "doc/mining",
        "doc/mining/proof-of-work-how",
        "doc/mining/summary",
        "doc/wallets",
        "doc/wallets/summary",
        "doc/wallets/op_return",
        "doc/l-identit\u00e0-digitale",
        "doc/untitled",
    ]


def test_repeated_titles_get_different_ids() -> None:
    assert ids(
        section("Note", 1), section("Note 2", 1), section("Note", 1), section("note", 1)
    ) == [
        "doc/note",
        "doc/note-2",
        "doc/note-3",
        "doc/note-4",
    ]


def test_ids_do_not_depend_on_chunk_sizes_or_on_the_text_before_the_first_heading() -> None:
    pages = (f"## Scope\n\n{TEXT}", *PAGES)

    def titled(result: ChunkedDocument) -> list[str]:
        return [node.id for node in walk(build_section_tree("doc", result.sections)) if node.title]

    expected = titled(chunk(*pages))
    assert expected[0] == "doc/scope"
    assert titled(chunk(*pages, parent_words=40, child_words=20, child_overlap=5)) == expected
    assert titled(chunk(f"{TEXT}\n\n{pages[0]}", *pages[1:])) == expected


@pytest.mark.parametrize("seed", ["1", "2"])
def test_ids_are_the_same_in_another_process(seed: str) -> None:
    script = (
        "from agentic_rag.ingest.sections import build_section_tree as build\n"
        "from agentic_rag.ingest.chunking.parent_child import Section\n"
        "a, b = Section('Keys', 1, 1, 1, []), Section('Private keys', 2, 1, 1, [])\n"
        "print(build('doc', [a, b, b])[0].model_dump_json())"
    )
    output = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONHASHSEED": seed},
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    keys, private = section("Keys", 1), section("Private keys", 2)
    [expected] = build_section_tree("doc", [keys, private, private])
    assert SectionNode.model_validate_json(output) == expected


def parent(number: int, title: str | None, page: int | None) -> ParentChunk:
    return ParentChunk(
        id=f"d_p{number:04d}", doc_id="d", namespace="n", text="Text.", section=title, page=page
    )


def test_stored_parents_are_grouped_by_consecutive_section() -> None:
    parents = [
        parent(0, "Intro", 1),
        parent(1, "Intro", 2),
        parent(2, "Mining", 5),
        parent(3, "Intro", 9),
    ]

    assert sections_from_parents(parents) == [
        Section("Intro", 1, 1, 2, ["d_p0000", "d_p0001"]),
        Section("Mining", 1, 5, 5, ["d_p0002"]),
        Section("Intro", 1, 9, 9, ["d_p0003"]),
    ]


def test_stored_parents_without_section_or_page_are_one_untitled_section() -> None:
    assert sections_from_parents([parent(0, None, None), parent(1, "", None)]) == [
        Section("", 1, None, None, ["d_p0000", "d_p0001"])
    ]
    assert sections_from_parents([]) == []


def test_stored_slides_give_the_page_span() -> None:
    slide = parent(0, "Intro", None).model_copy(update={"slide": 4})

    assert sections_from_parents([slide]) == [Section("Intro", 1, 4, 4, ["d_p0000"])]


def test_a_title_can_be_repeated_many_times() -> None:
    start = time.perf_counter()
    nodes = build_section_tree("doc", [section("Exercise", 1)] * 30_000)
    assert time.perf_counter() - start < 10
    assert [nodes[0].id, nodes[1].id, nodes[-1].id] == [
        "doc/exercise",
        "doc/exercise-2",
        "doc/exercise-30000",
    ]
