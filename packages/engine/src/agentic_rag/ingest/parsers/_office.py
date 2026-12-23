"""Helpers shared by the Office parsers."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import IO
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from agentic_rag.config import ParsingConfig
from agentic_rag.ingest.parsers.base import UnreadableDocument

# Encrypted OOXML files and pre-2007 Office files are OLE containers, not ZIP archives.
_OLE_SIGNATURE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_PIECE = 1 << 20


@contextmanager
def open_office_file(path: Path, limits: ParsingConfig) -> Iterator[IO[bytes]]:
    """Open a file for python-docx or python-pptx. Read all of it inside the `with` block.

    Both libraries look at most of a file only when its content is asked for, so damage can
    show up long after the constructor.

    Raises:
        UnreadableDocument: If the file is corrupt, password-protected or over a limit.
    """
    content = path.read_bytes()
    if content.startswith(_OLE_SIGNATURE):
        raise UnreadableDocument(
            f"{path.name}: the file is password-protected or in a pre-2007 Office format"
        )
    try:
        if problem := _find_excess(content, limits):
            raise UnreadableDocument(f"{path.name}: {problem}")
        yield BytesIO(content)
    except UnreadableDocument:
        raise
    except Exception as error:  # zipfile, lxml and the libraries share no base class
        file_format = path.suffix[1:].upper()
        raise UnreadableDocument(
            f"{path.name}: the file is corrupt or not a valid {file_format} "
            f"({type(error).__name__})"
        ) from error


def _find_excess(content: bytes, limits: ParsingConfig) -> str | None:
    """Say which limit the archive exceeds, unpacking it one piece at a time."""
    with ZipFile(BytesIO(content)) as archive:
        parts = archive.infolist()
        if len(parts) > limits.max_parts:
            return f"the file has {len(parts)} parts, more than the {limits.max_parts} allowed"
        if sum(part.file_size for part in parts) > limits.max_unpacked_mb * 1_000_000:
            return f"the file unpacks to more than the {limits.max_unpacked_mb} MB allowed"
        for part in parts:
            if part.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
                return "the file uses a compression that Office does not"
            # zipfile unpacks all of a part before it cuts it to the size in the directory. Ask
            # for one byte more, to find out whether that size is true.
            declared = part.file_size
            part.file_size += 1
            size = 0
            with archive.open(part) as file:
                while piece := file.read(_PIECE):
                    size += len(piece)
            if size != declared:
                return "the size of a part is not the one in the file's directory"
    return None


def table_text(rows: Iterable[Iterable[str]]) -> str:
    """Format a table as one pipe-delimited line per row, skipping empty rows."""
    lines = []
    for row in rows:
        cells = [" ".join(cell.split()) for cell in row]
        if any(cells):
            lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)
