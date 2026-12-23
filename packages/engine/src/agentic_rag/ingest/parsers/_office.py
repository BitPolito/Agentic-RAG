"""Helpers shared by the Office parsers."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import IO

from agentic_rag.ingest.parsers.base import UnreadableDocument

# Encrypted OOXML files and pre-2007 Office files are OLE containers, not ZIP archives.
_OLE_SIGNATURE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


@contextmanager
def open_office_file(path: Path) -> Iterator[IO[bytes]]:
    """Open a file for python-docx or python-pptx. Read all of it inside the `with` block.

    Both libraries look at most of a file only when its content is asked for, so damage can
    show up long after the constructor.

    Raises:
        UnreadableDocument: If the file is corrupt or password-protected.
    """
    content = path.read_bytes()
    if content.startswith(_OLE_SIGNATURE):
        raise UnreadableDocument(
            f"{path.name}: the file is password-protected or in a pre-2007 Office format"
        )
    try:
        yield BytesIO(content)
    except Exception as error:  # zipfile, lxml and the libraries share no base class
        file_format = path.suffix[1:].upper()
        raise UnreadableDocument(
            f"{path.name}: the file is corrupt or not a valid {file_format} "
            f"({type(error).__name__})"
        ) from error


def table_text(rows: Iterable[Iterable[str]]) -> str:
    """Format a table as one pipe-delimited line per row, skipping empty rows."""
    lines = []
    for row in rows:
        cells = [" ".join(cell.split()) for cell in row]
        if any(cells):
            lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)
