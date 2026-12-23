"""The interface every file parser implements."""

from pathlib import Path
from typing import Protocol

from agentic_rag.types import Document

UNASSIGNED_NAMESPACE = "unassigned"
"""Namespace of a parsed document until the caller sets the real one."""


class UnreadableDocument(ValueError):
    """The file is corrupt, password-protected or over a limit of `ParsingConfig`.

    The message names it without its path.
    """


class Parser(Protocol):
    """Turns one file into a `Document`."""

    def parse(self, path: Path) -> Document:
        """Parse a file.

        A parser only knows the file, so `id` is the file name and `namespace` is
        `UNASSIGNED_NAMESPACE`: the caller replaces both. Content that could not be
        extracted is listed in `metadata["warnings"]`.

        Raises:
            UnreadableDocument: If the file is corrupt, wherever in the file the damage is,
                password-protected or over a limit.
        """
        ...
