import re

from agentic_rag.ingest.clean.boilerplate import clean_document, detect_boilerplate
from agentic_rag.ingest.clean.rules import CleaningRule
from agentic_rag.types import Block, BlockKind, Document


def document(*pages: str) -> Document:
    return Document(
        id="d",
        namespace="n",
        source_name="d.pdf",
        mime_type="application/pdf",
        blocks=[
            Block(kind=BlockKind.PARAGRAPH, text=text, page=number)
            for number, text in enumerate(pages, start=1)
            if text
        ],
    )


def texts(cleaned: Document) -> list[str]:
    return [block.text for block in cleaned.blocks]


def test_detection_runs_only_from_five_pages() -> None:
    assert detect_boilerplate(document(*["Header"] * 4)) == set()
    assert detect_boilerplate(document(*["Header"] * 5)) == {"Header"}


def test_a_line_is_boilerplate_from_thirty_percent_of_the_pages() -> None:
    pages = [f"Page {number}" for number in range(10)]

    assert detect_boilerplate(document(*["Header"] * 2, *pages[2:])) == set()
    assert detect_boilerplate(document(*["Header"] * 3, *pages[3:])) == {"Header"}


def test_pages_without_text_count_as_pages() -> None:
    assert detect_boilerplate(document("Header", "", "", "a", "b", "c", "Header")) == set()


def test_lines_of_three_characters_or_fewer_are_never_boilerplate() -> None:
    assert detect_boilerplate(document(*["abc"] * 6)) == set()


def test_a_line_repeated_on_one_page_counts_once() -> None:
    pages = [f"Page {number}" for number in range(5)]

    assert detect_boilerplate(document("again\nagain\nagain", *pages)) == set()


def test_a_line_repeated_in_the_blocks_of_one_slide_counts_once() -> None:
    blocks = [
        Block(kind=BlockKind.PARAGRAPH, text="again", slide=number) for number in (1, 1, 1, 7)
    ]

    assert detect_boilerplate(document().model_copy(update={"blocks": blocks})) == set()


def test_text_without_a_location_is_never_boilerplate() -> None:
    blocks = [Block(kind=BlockKind.PARAGRAPH, text="Header")] * 6

    assert detect_boilerplate(document().model_copy(update={"blocks": blocks})) == set()


def test_without_rules_only_generic_cleaning_runs() -> None:
    book_specific = (
        "8 | Chapter 1: Keys\nwww.EBooksWorld.ir\n## 32\n219\nsoft\u00adhyphen\n## xiv\n"
        "Ammous c01.tex V1 - 03/05/2018 1:08pm Page 10"
    )

    cleaned = clean_document(document(f"Header\n{book_specific}\n\n\n\nEnd", *["Header\nabc"] * 4))

    assert texts(cleaned) == [f"{book_specific}\n\nEnd"] + ["abc"] * 4


def test_removed_text_is_reported_after_the_parser_warnings() -> None:
    parsed = document(*["Header\nText 219 219"] * 5).model_copy(
        update={"metadata": {"page_count": 5, "warnings": ["page 6 has no extractable text"]}}
    )

    cleaned = clean_document(
        parsed, [CleaningRule(re.compile(r"\d+")), CleaningRule(re.compile("absent"))]
    )

    assert cleaned.metadata == {
        "page_count": 5,
        "warnings": [
            "page 6 has no extractable text",
            "cleaning rules removed or replaced text (10): '219'",
            "removed lines repeated across pages (5): 'Header'",
        ],
    }


def test_clean_document_is_unchanged() -> None:
    parsed = document("Bitcoin uses proof of work.")

    assert clean_document(parsed) == parsed


def test_blocks_left_empty_are_dropped_and_the_others_keep_their_fields() -> None:
    heading = Block(kind=BlockKind.HEADING, text="Keys", level=2, page=2)
    parsed = document("219").model_copy(update={"blocks": [*document("219").blocks, heading]})

    assert clean_document(parsed, [CleaningRule(re.compile(r"\d+"))]).blocks == [heading]
