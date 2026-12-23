from pathlib import Path

import pytest
from agentic_rag.ingest.parsers.base import UnreadableDocument
from agentic_rag.ingest.parsers.pptx import PptxParser
from agentic_rag.types import Block, BlockKind, Document
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.presentation import Presentation as Deck
from pptx.util import Inches

BOX = (Inches(1), Inches(1), Inches(5), Inches(2))
TITLE_AND_BODY, BLANK = 1, 6
ALTERNATE_CONTENT = "{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent"


def parse(deck: Deck, directory: Path) -> Document:
    path = directory / "deck.pptx"
    deck.save(str(path))
    return PptxParser().parse(path)


def test_slides_are_numbered_from_one_to_n(tmp_path: Path) -> None:
    deck = Presentation()
    for text in ("Keys", "Addresses", "Signatures"):
        slide = deck.slides.add_slide(deck.slide_layouts[BLANK])
        slide.shapes.add_textbox(*BOX).text_frame.text = text

    document = parse(deck, tmp_path)

    # The blocks are far below 25 words: dropping short text is not the parser's job.
    assert [(block.slide, block.text) for block in document.blocks] == [
        (1, "Keys"),
        (2, "Addresses"),
        (3, "Signatures"),
    ]
    assert document.metadata == {"slide_count": 3, "warnings": []}


def test_title_body_and_notes_are_kept_once_and_in_order(tmp_path: Path) -> None:
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[TITLE_AND_BODY])
    slide.shapes.title.text = "Merkle trees"
    slide.placeholders[1].text = "Hash trees enable SPV proofs."
    slide.notes_slide.notes_text_frame.text = "Mention O(log n) verification."

    assert parse(deck, tmp_path).blocks == [
        Block(kind=BlockKind.HEADING, text="Merkle trees", level=2, slide=1),
        Block(kind=BlockKind.PARAGRAPH, text="Hash trees enable SPV proofs.", slide=1),
        Block(kind=BlockKind.PARAGRAPH, text="Mention O(log n) verification.", slide=1),
    ]


def test_table_rows_keep_their_columns(tmp_path: Path) -> None:
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[BLANK])
    table = slide.shapes.add_table(2, 2, *BOX).table
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Value"
    table.cell(1, 1).text = "10\nminutes"

    assert parse(deck, tmp_path).blocks == [
        Block(kind=BlockKind.TABLE, text="| Metric | Value |\n|  | 10 minutes |", slide=1)
    ]


def test_text_in_nested_groups_is_extracted(tmp_path: Path) -> None:
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[BLANK])
    group = slide.shapes.add_group_shape().shapes.add_group_shape()
    group.shapes.add_textbox(*BOX).text_frame.text = "Nested"

    assert [block.text for block in parse(deck, tmp_path).blocks] == ["Nested"]


def test_slide_without_text_is_reported(tmp_path: Path) -> None:
    deck = Presentation()
    deck.slides.add_slide(deck.slide_layouts[BLANK])

    document = parse(deck, tmp_path)

    assert document.blocks == []
    assert document.metadata["warnings"] == ["slide 1 has no extractable text"]


def test_chart_is_reported(tmp_path: Path) -> None:
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[TITLE_AND_BODY])
    slide.shapes.title.text = "Hash rate"
    data = CategoryChartData()  # type: ignore[no-untyped-call]
    data.categories = ["2024", "2025"]
    data.add_series("EH/s", (600, 900))  # type: ignore[no-untyped-call]
    slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, *BOX, data)

    assert parse(deck, tmp_path).metadata["warnings"] == [
        "slide 1 has a chart, diagram, equation or embedded object that was not extracted"
    ]


def test_shape_with_an_alternate_version_is_reported(tmp_path: Path) -> None:
    # PowerPoint wraps shapes that contain equations this way, and python-pptx skips them.
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[BLANK])
    slide.shapes.add_textbox(*BOX).text_frame.text = "Difficulty"
    shapes = slide.shapes.element
    shapes.append(shapes.makeelement(ALTERNATE_CONTENT))

    assert parse(deck, tmp_path).metadata["warnings"] == [
        "slide 1 has a chart, diagram, equation or embedded object that was not extracted"
    ]


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"", "the file is corrupt or not a valid PPTX (BadZipFile)"),
        (b"not a deck", "the file is corrupt or not a valid PPTX (BadZipFile)"),
        (
            b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1rest",
            "the file is password-protected or in a pre-2007 Office format",
        ),
    ],
)
def test_unreadable_file_raises_a_readable_error(
    tmp_path: Path, content: bytes, reason: str
) -> None:
    path = tmp_path / "deck.pptx"
    path.write_bytes(content)

    with pytest.raises(UnreadableDocument) as error:
        PptxParser().parse(path)

    assert str(error.value) == f"deck.pptx: {reason}"


def test_missing_slide_raises_a_readable_error(tmp_path: Path) -> None:
    deck = Presentation()
    deck.slides.add_slide(deck.slide_layouts[BLANK])
    deck.slides._sldIdLst.sldId_lst[0].rId = "rId999"

    with pytest.raises(UnreadableDocument, match=r"^deck\.pptx: the file is corrupt"):
        parse(deck, tmp_path)
