import pytest
from agentic_rag.ingest.chunking.blocks import split_blocks
from agentic_rag.types import Block, BlockKind, Document


def document(*blocks: Block) -> Document:
    return Document(
        id="d", namespace="n", source_name="d.pdf", mime_type="application/pdf", blocks=list(blocks)
    )


def page(text: str, number: int = 1) -> Block:
    return Block(kind=BlockKind.PARAGRAPH, text=text, page=number)


def split(text: str) -> list[tuple[str, str]]:
    return [(block.kind.value, block.text) for block in split_blocks(document(page(text))).blocks]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "## Consensus\n\nSome paragraph text here.",
            [("heading", "Consensus"), ("paragraph", "Some paragraph text here.")],
        ),
        (
            "Bitcoin uses proof of work to order transactions.",
            [("paragraph", "Bitcoin uses proof of work to order transactions.")],
        ),
        (
            "Given the difficulty:\n\n$$H(x) < T$$\n\nthe miner wins.",
            [
                ("paragraph", "Given the difficulty:"),
                ("formula", "$$H(x) < T$$"),
                ("paragraph", "the miner wins."),
            ],
        ),
        (
            "Example:\n\n```python\nprint('hello')\n```\n\nDone.",
            [
                ("paragraph", "Example:"),
                ("code", "```python\nprint('hello')\n```"),
                ("paragraph", "Done."),
            ],
        ),
        (
            "Fields:\n| Field | Size |\n|---|---|\n| nonce | 4 |\nAll in bytes.",
            [
                ("paragraph", "Fields:"),
                ("table", "| Field | Size |\n|---|---|\n| nonce | 4 |"),
                ("paragraph", "All in bytes."),
            ],
        ),
        ("| a |\n\n| b |", [("table", "| a |"), ("table", "| b |")]),
        ("", []),
        ("   \n\n  \t ", []),
    ],
)
def test_text_is_classified_like_academy(text: str, expected: list[tuple[str, str]]) -> None:
    assert split(text) == expected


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
def test_running_headers_are_dropped_without_breaking_the_paragraph(heading: str) -> None:
    assert split(f"The nonce\n{heading}\nis a number.") == [
        ("paragraph", "The nonce\nis a number.")
    ]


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
    assert split(heading) == [("heading", heading.lstrip("# "))]


def test_dropped_headings_are_reported_after_the_parser_warnings() -> None:
    parsed = document(page("## 32\n\nText"), page("## xiv\n\n## 32", 2)).model_copy(
        update={"metadata": {"page_count": 2, "warnings": ["page 3 has no extractable text"]}}
    )

    assert split_blocks(parsed).metadata == {
        "page_count": 2,
        "warnings": [
            "page 3 has no extractable text",
            "dropped headings that look like running headers (3): '32', 'xiv'",
        ],
    }


def test_blocks_keep_their_location_and_headings_their_level() -> None:
    slide = Block(kind=BlockKind.PARAGRAPH, text="On a slide", slide=4)

    assert split_blocks(document(page("# Keys\n\n#### Detail\n\nText", 7), slide)).blocks == [
        Block(kind=BlockKind.HEADING, text="Keys", level=1, page=7),
        Block(kind=BlockKind.HEADING, text="Detail", level=4, page=7),
        Block(kind=BlockKind.PARAGRAPH, text="Text", page=7),
        slide,
    ]


def test_blocks_the_parser_already_classified_are_unchanged() -> None:
    parsed = document(
        Block(kind=BlockKind.HEADING, text="32", level=1),
        Block(kind=BlockKind.TABLE, text="| $$x$$ |"),
    )

    assert split_blocks(parsed) == parsed


def test_dollar_signs_inside_code_do_not_break_the_code_block() -> None:
    code = "```bash\necho $$ > pid\n# comment\nkill $$\n```"

    assert split(code) == [("code", code)]
