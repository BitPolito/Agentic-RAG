"""PowerPoint parser. Needs the `office` extra."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from pptx import Presentation
from pptx.shapes.autoshape import Shape
from pptx.shapes.base import BaseShape
from pptx.shapes.graphfrm import GraphicFrame
from pptx.shapes.group import GroupShape
from pydantic import JsonValue

from agentic_rag.config import ParsingConfig
from agentic_rag.ingest.parsers._office import open_office_file, table_text
from agentic_rag.ingest.parsers.base import UNASSIGNED_NAMESPACE, UnreadableDocument
from agentic_rag.types import Block, BlockKind, Document

_ALTERNATE_CONTENT = "{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent"


def _flatten(shapes: Iterable[BaseShape]) -> Iterator[BaseShape]:
    for shape in shapes:
        if isinstance(shape, GroupShape):
            yield from _flatten(shape.shapes)
        else:
            yield shape


@dataclass(frozen=True)
class PptxParser:
    """Extracts the title, body, tables and speaker notes of each slide."""

    config: ParsingConfig = field(default_factory=ParsingConfig)

    def parse(self, path: Path) -> Document:
        """Parse a presentation. See `Parser.parse`."""
        blocks: list[Block] = []
        warnings: list[JsonValue] = []

        with open_office_file(path, self.config) as file:
            slides = Presentation(file).slides
            if len(slides) > self.config.max_pages:
                raise UnreadableDocument(
                    f"{path.name}: the file has {len(slides)} slides, more than the "
                    f"{self.config.max_pages} allowed"
                )
            if len({slide.part for slide in slides}) < len(slides):
                raise UnreadableDocument(f"{path.name}: the file lists a slide more than once")
            for number, slide in enumerate(slides, start=1):
                contents: list[tuple[BlockKind, str]] = []
                title = slide.shapes.title
                if title is not None:
                    contents.append((BlockKind.HEADING, title.text_frame.text))

                # python-pptx does not iterate over alternate content.
                incomplete = next(slide.shapes.element.iter(_ALTERNATE_CONTENT), None) is not None
                for shape in _flatten(slide.shapes):
                    if isinstance(shape, Shape) and shape != title:
                        contents.append((BlockKind.PARAGRAPH, shape.text_frame.text))
                    elif isinstance(shape, GraphicFrame):
                        if shape.has_table:
                            rows = ([cell.text for cell in row.cells] for row in shape.table.rows)
                            contents.append((BlockKind.TABLE, table_text(rows)))
                        else:
                            incomplete = True

                if slide.has_notes_slide and (notes := slide.notes_slide.notes_text_frame):
                    contents.append((BlockKind.PARAGRAPH, notes.text))

                slide_blocks = [
                    Block(
                        kind=kind,
                        text=text.strip(),
                        level=2 if kind is BlockKind.HEADING else None,
                        slide=number,
                    )
                    for kind, text in contents
                    if text.strip()
                ]
                blocks += slide_blocks
                if not slide_blocks:
                    warnings.append(f"slide {number} has no extractable text")
                if incomplete:
                    warnings.append(
                        f"slide {number} has a chart, diagram, equation or embedded object "
                        "that was not extracted"
                    )

        return Document(
            id=path.name,
            namespace=UNASSIGNED_NAMESPACE,
            source_name=path.name,
            mime_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            blocks=blocks,
            metadata={"slide_count": len(slides), "warnings": warnings},
        )
