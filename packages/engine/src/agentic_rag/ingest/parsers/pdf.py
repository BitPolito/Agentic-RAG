"""PDF parser. Needs the `pdf` extra."""

from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
import pymupdf4llm
from pydantic import JsonValue

from agentic_rag.config import ParsingConfig
from agentic_rag.ingest.parsers.base import UNASSIGNED_NAMESPACE, UnreadableDocument
from agentic_rag.types import Block, BlockKind, Document


@dataclass(frozen=True)
class PdfParser:
    """Extracts the text layer of a PDF as one Markdown block per page."""

    config: ParsingConfig = field(default_factory=ParsingConfig)

    def parse(self, path: Path) -> Document:
        """Parse a PDF. See `Parser.parse`."""
        try:
            pdf = pymupdf.open(path, filetype="pdf")
        except pymupdf.FileDataError:
            # The original message contains the full path.
            raise UnreadableDocument(f"{path.name}: the file is empty or not a valid PDF") from None

        with pdf:
            if pdf.needs_pass:
                raise UnreadableDocument(f"{path.name}: the file is password-protected")
            warnings: list[JsonValue] = []
            if pdf.is_repaired:
                warnings.append("the file is damaged and was repaired, so text may be missing")
            try:
                page_count = pdf.page_count
                if page_count > self.config.max_pages:
                    raise UnreadableDocument(
                        f"{path.name}: the file has {page_count} pages, more than the "
                        f"{self.config.max_pages} allowed"
                    )
                # OCR is on by default and depends on the engines installed on the machine.
                pages = pymupdf4llm.to_markdown(pdf, page_chunks=True, use_ocr=False)
            except UnreadableDocument:
                raise
            except Exception as error:  # MuPDF and its Python layers share no base class
                raise UnreadableDocument(
                    f"{path.name}: the file is damaged and cannot be read ({type(error).__name__})"
                ) from error

        blocks = []
        for number, page in enumerate(pages, start=1):
            if text := page["text"].strip():
                blocks.append(Block(kind=BlockKind.PARAGRAPH, text=text, page=number))
            else:
                warnings.append(f"page {number} has no extractable text")

        return Document(
            id=path.name,
            namespace=UNASSIGNED_NAMESPACE,
            source_name=path.name,
            mime_type="application/pdf",
            blocks=blocks,
            metadata={"page_count": page_count, "warnings": warnings},
        )
