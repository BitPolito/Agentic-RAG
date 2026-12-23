"""Helpers shared by the Office parsers."""

from collections.abc import Callable, Iterable
from io import BytesIO
from pathlib import Path
from typing import IO, TypeVar

from agentic_rag.ingest.parsers.base import UnreadableDocument

T = TypeVar("T")

# Encrypted OOXML files and pre-2007 Office files are OLE containers, not ZIP archives.
_OLE_SIGNATURE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def open_office_file(path: Path, opener: Callable[[IO[bytes]], T]) -> T:
    """Open a file with a python-docx or python-pptx constructor.

    Raises:
        UnreadableDocument: If the file is corrupt or password-protected.
    """
    content = path.read_bytes()
    if content.startswith(_OLE_SIGNATURE):
        raise UnreadableDocument(
            f"{path.name}: the file is password-protected or in a pre-2007 Office format"
        )
    try:
        return opener(BytesIO(content))
    except Exception as error:  # zipfile, lxml and the libraries share no base class
        file_format = path.suffix[1:].upper()
        raise UnreadableDocument(
            f"{path.name}: the file is corrupt or not a valid {file_format} "
            f"({type(error).__name__})"
        ) from None


def table_text(rows: Iterable[Iterable[str]]) -> str:
    """Format a table as one pipe-delimited line per row, skipping empty rows."""
    lines = []
    for row in rows:
        cells = [" ".join(cell.split()) for cell in row]
        if any(cells):
            lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)
