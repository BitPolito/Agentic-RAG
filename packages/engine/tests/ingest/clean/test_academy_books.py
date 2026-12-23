"""The expected values come from Academy's own functions, run on the same input."""

import runpy
from pathlib import Path

import pytest
from agentic_rag.ingest.chunking.blocks import split_blocks
from agentic_rag.ingest.clean.boilerplate import clean_document
from agentic_rag.types import Block, BlockKind, Document

RULES = runpy.run_path(str(Path(__file__).parents[5] / "examples" / "rules" / "academy_books.py"))[
    "ACADEMY_BOOK_RULES"
]


def clean_and_split(*pages: str) -> list[tuple[int | None, str, str]]:
    document = Document(
        id="d",
        namespace="n",
        source_name="d.pdf",
        mime_type="application/pdf",
        blocks=[
            Block(kind=BlockKind.PARAGRAPH, text=text, page=number)
            for number, text in enumerate(pages, start=1)
        ],
    )
    blocks = split_blocks(clean_document(document, RULES)).blocks
    return [(block.page, block.kind.value, block.text) for block in blocks]


def test_book_pages_match_academy() -> None:
    header = "The Bitcoin Standard\n"

    assert clean_and_split(
        header + "8 | Chapter 1: Introduction\n\nMoney moves\nwww.EBooksWorld.ir \nacross time.",
        header + "## 32\n\nGold is hard\n219\nto pro\u00adduce.",
        header + "## 34 T H E B I T C O I N S T A N D A R D\n\n"
        "Ammous c01.tex V1 - 03/05/2018 1:08pm Page 10\nIn 2009 Bitcoin began.",
        header + "## Digital Money\n\nVisit www.example.com/\nfor 21 million reasons.",
        header + "## P R O L O G U E\n\nThe nonce\n## xiv\nis a number.",
        header + "## viii C O N T E N T S\n\n## ~~k~~\n\nBlocks are ten minutes apart.",
    ) == [
        (1, "paragraph", "Money moves\n\nacross time."),
        (2, "paragraph", "Gold is hard\n\nto produce."),
        (3, "paragraph", "In 2009 Bitcoin began."),
        (4, "heading", "Digital Money"),
        (4, "paragraph", "Visit for 21 million reasons."),
        (5, "paragraph", "The nonce\nis a number."),
        (6, "paragraph", "Blocks are ten minutes apart."),
    ]


@pytest.mark.parametrize(
    "heading",
    [
        "## 32",
        "# 44",
        "## 34 T H E B I T C O I N S T A N D A R D",
        "## P R O L O G U E",
        "## B I B L I O G R A P H Y",
        "## viii C O N T E N T S",
        "## ~~k~~",
        "## xiv",
        "## xviii",
    ],
)
def test_running_headers_are_removed(heading: str) -> None:
    assert clean_and_split(f"{heading}\n\nText") == [(1, "paragraph", "Text")]


@pytest.mark.parametrize(
    "heading",
    [
        "## Introduction",
        "# Proof of Work",
        "### The UTXO Model",
        "## Chapter 3: Consensus",
        "## Bitcoin",
    ],
)
def test_genuine_headings_are_kept(heading: str) -> None:
    assert clean_and_split(heading) == [(1, "heading", heading.lstrip("# "))]


def test_a_running_header_does_not_take_the_next_line_with_it() -> None:
    assert clean_and_split("## P R O L O G U E\nTHE END") == [(1, "paragraph", "THE END")]
