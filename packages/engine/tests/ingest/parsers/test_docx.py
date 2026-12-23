import time
from copy import deepcopy
from pathlib import Path

import pytest
from agentic_rag.ingest.parsers.base import UnreadableDocument
from agentic_rag.ingest.parsers.docx import _TEXT_ELEMENT, DocxParser
from agentic_rag.types import Block, BlockKind, Document
from docx import Document as new_docx
from docx.document import Document as Docx
from docx.enum.style import WD_STYLE_TYPE
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def parse(docx: Docx, directory: Path) -> Document:
    path = directory / "notes.docx"
    docx.save(str(path))
    return DocxParser().parse(path)


def test_heading_levels_are_preserved(tmp_path: Path) -> None:
    docx = new_docx()
    for level in range(1, 10):
        docx.add_heading(f"Level {level}", level)

    blocks = parse(docx, tmp_path).blocks

    assert [(block.kind, block.text, block.level) for block in blocks] == [
        (BlockKind.HEADING, f"Level {level}", level) for level in range(1, 10)
    ]


@pytest.mark.parametrize("style", ["Heading Appendix", "Heading 10000"])
def test_heading_style_without_a_level_of_word_is_level_two(tmp_path: Path, style: str) -> None:
    docx = new_docx()
    docx.styles.add_style(style, WD_STYLE_TYPE.PARAGRAPH)
    docx.add_paragraph("Appendix", style)

    assert parse(docx, tmp_path).blocks == [Block(kind=BlockKind.HEADING, text="Appendix", level=2)]


def test_tables_are_kept_in_document_order(tmp_path: Path) -> None:
    docx = new_docx()
    docx.add_paragraph("Before")
    table = docx.add_table(2, 2)
    table.cell(0, 0).text = "Field"
    table.cell(0, 1).text = "Size"
    table.cell(1, 0).text = "nonce"
    table.cell(1, 1).add_table(1, 1).cell(0, 0).text = "4 bytes"
    docx.add_paragraph("After")

    document = parse(docx, tmp_path)

    assert document.blocks == [
        Block(kind=BlockKind.PARAGRAPH, text="Before"),
        Block(kind=BlockKind.TABLE, text="| Field | Size |\n| nonce | 4 bytes |"),
        Block(kind=BlockKind.PARAGRAPH, text="After"),
    ]
    assert document.metadata == {"warnings": []}


def test_the_text_of_a_merged_cell_is_kept_once(tmp_path: Path) -> None:
    docx = new_docx()
    table = docx.add_table(3, 3)
    for number, cell in enumerate(table._cells):
        cell.text = str(number)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "wide"
    table.cell(1, 0).merge(table.cell(2, 0)).text = "tall"

    assert [block.text for block in parse(docx, tmp_path).blocks] == [
        "| wide |  | 2 |\n| tall | 4 | 5 |\n|  | 7 | 8 |"
    ]


def test_a_cell_cannot_be_wider_than_a_table_of_word(tmp_path: Path) -> None:
    docx = new_docx()
    table = docx.add_table(1, 1)
    table.cell(0, 0).text = "wide"
    table.cell(0, 0)._tc.grid_span = 100_000

    (block,) = parse(docx, tmp_path).blocks

    assert block.text.count("wide") == 1
    assert block.text.count("|") == 64


def test_a_cell_can_be_merged_over_many_rows(tmp_path: Path) -> None:
    docx = new_docx()
    table = docx.add_table(1, 1)
    table.cell(0, 0).text = "tall"
    table.cell(0, 0)._tc.vMerge = "restart"
    row = deepcopy(table._tbl.tr_lst[0])
    row.tc_lst[0].vMerge = "continue"
    for _ in range(1500):
        table._tbl.append(deepcopy(row))

    assert [block.text for block in parse(docx, tmp_path).blocks] == ["| tall |"]


def test_document_without_text_is_reported(tmp_path: Path) -> None:
    docx = new_docx()
    docx.add_paragraph("  ")
    docx.add_table(1, 1)

    document = parse(docx, tmp_path)

    assert document.blocks == []
    assert document.metadata["warnings"] == ["the document has no extractable text"]


@pytest.mark.parametrize("tag", ["w:sdt", "w:ins"])
def test_text_that_python_docx_skips_is_reported(tmp_path: Path, tag: str) -> None:
    docx = new_docx()
    docx.add_paragraph("Visible")
    paragraph = docx.add_paragraph("Skipped")._p
    wrapper = OxmlElement(tag)
    paragraph.addprevious(wrapper)
    wrapper.append(paragraph)

    document = parse(docx, tmp_path)

    assert [block.text for block in document.blocks] == ["Visible"]
    assert document.metadata["warnings"] == [
        "text in text boxes, content controls, tracked changes or equations was not extracted"
    ]


def test_headers_and_footers_are_reported(tmp_path: Path) -> None:
    docx = new_docx()
    docx.add_paragraph("Body")
    docx.sections[0].header.paragraphs[0].text = "Course notes"
    docx.sections[0].footer.is_linked_to_previous = False

    assert parse(docx, tmp_path).metadata["warnings"] == ["text in the header was not extracted"]


def test_side_text_is_searched_in_a_time_proportional_to_its_size() -> None:
    start = time.perf_counter()
    assert not _TEXT_ELEMENT.search(b"<w:t " * 40_000)
    assert time.perf_counter() - start < 2


def test_truncated_file_raises_a_readable_error(tmp_path: Path) -> None:
    path = tmp_path / "notes.docx"
    new_docx().save(str(path))
    path.write_bytes(path.read_bytes()[:2000])

    with pytest.raises(UnreadableDocument) as error:
        DocxParser().parse(path)

    assert str(error.value) == ("notes.docx: the file is corrupt or not a valid DOCX (BadZipFile)")


def test_damage_found_while_reading_the_text_raises_a_readable_error(tmp_path: Path) -> None:
    docx = new_docx()
    table = docx.add_table(1, 2)
    table.cell(0, 0).merge(table.cell(0, 1))
    span = table._tbl.xpath(".//w:gridSpan")[0]
    span.set(qn("w:val"), "two")

    with pytest.raises(UnreadableDocument, match=r"^notes\.docx: the file is corrupt"):
        parse(docx, tmp_path)


def test_damage_found_while_looking_for_skipped_text_raises_a_readable_error(
    tmp_path: Path,
) -> None:
    docx = new_docx()
    docx.part.rels.get_or_add_ext_rel(RELATIONSHIP_TYPE.FOOTER, "footer.xml")

    with pytest.raises(UnreadableDocument, match=r"^notes\.docx: the file is corrupt"):
        parse(docx, tmp_path)
