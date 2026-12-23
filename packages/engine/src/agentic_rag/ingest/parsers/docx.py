"""Word parser. Needs the `office` extra."""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from docx import Document as open_docx
from docx.document import Document as Docx
from docx.table import Table, _Cell, _Row
from docx.text.paragraph import Paragraph
from pydantic import JsonValue

from agentic_rag.config import ParsingConfig
from agentic_rag.ingest.parsers._office import open_office_file, table_text
from agentic_rag.ingest.parsers.base import UNASSIGNED_NAMESPACE
from agentic_rag.types import Block, BlockKind, Document

# python-docx only reads text whose ancestors are all in this list.
_READ_ANCESTORS = ("document", "body", "tbl", "tr", "tc", "p", "hyperlink", "r")
_SKIPPED_TEXT = (
    ".//m:oMath | .//w:t[ancestor::*[not("
    + " or ".join(f"self::w:{name}" for name in _READ_ANCESTORS)
    + ")]]"
)
_SIDE_PARTS = ("header", "footer", "footnotes", "endnotes")
_TEXT_ELEMENT = re.compile(rb"<w:t(?: [^<>]*)?>\s*[^<\s]")
_MAX_COLUMNS = 63  # of a table in Word


def _cell_texts(cell: _Cell) -> Iterator[str]:
    for item in cell.iter_inner_content():
        if isinstance(item, Paragraph):
            yield item.text
        else:
            for row in item.rows:
                yield from _row_texts(row)


def _row_texts(row: _Row) -> Iterator[str]:
    """Return one text per column. A merged cell has its text in the first one only.

    `row.cells` would repeat the text in every row and column that the cell covers.
    """
    for tc in row._tr.tc_lst:
        is_covered = tc.vMerge == "continue"
        yield "" if is_covered else " ".join(_cell_texts(_Cell(tc, row.table)))
        yield from [""] * (min(tc.grid_span, _MAX_COLUMNS) - 1)


def _table_block(table: Table) -> Block:
    return Block(kind=BlockKind.TABLE, text=table_text(map(_row_texts, table.rows)))


def _paragraph_block(paragraph: Paragraph) -> Block:
    text = paragraph.text.strip()
    style = (paragraph.style.name if paragraph.style else None) or ""
    if not style.startswith("Heading"):
        return Block(kind=BlockKind.PARAGRAPH, text=text)
    number = style.split()[-1]
    # Word has nine levels.
    level = int(number) if len(number) == 1 and number.isdecimal() else 2
    return Block(kind=BlockKind.HEADING, text=text, level=level)


def _skipped_content(docx: Docx) -> Iterator[str]:
    if docx.element.body.xpath(_SKIPPED_TEXT):
        yield (
            "text in text boxes, content controls, tracked changes or equations was not extracted"
        )
    side_parts = {
        name
        for rel in docx.part.rels.values()
        if (name := rel.reltype.rsplit("/", 1)[-1]) in _SIDE_PARTS
        and _TEXT_ELEMENT.search(rel.target_part.blob)
    }
    for name in sorted(side_parts):
        yield f"text in the {name} was not extracted"


@dataclass(frozen=True)
class DocxParser:
    """Extracts headings, paragraphs and tables, in document order.

    Blocks have no page number, because a DOCX file does not store one.
    """

    config: ParsingConfig = field(default_factory=ParsingConfig)

    def parse(self, path: Path) -> Document:
        """Parse a Word document. See `Parser.parse`."""
        with open_office_file(path, self.config) as file:
            docx = open_docx(file)
            blocks = [
                _paragraph_block(item) if isinstance(item, Paragraph) else _table_block(item)
                for item in docx.iter_inner_content()
            ]
            warnings: list[JsonValue] = list(_skipped_content(docx))
        blocks = [block for block in blocks if block.text]
        if not blocks:
            warnings.append("the document has no extractable text")

        return Document(
            id=path.name,
            namespace=UNASSIGNED_NAMESPACE,
            source_name=path.name,
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            blocks=blocks,
            metadata={"warnings": warnings},
        )
