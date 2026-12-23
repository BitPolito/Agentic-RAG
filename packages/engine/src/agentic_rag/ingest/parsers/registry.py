"""Choice of a parser by file extension."""

from pathlib import Path

from agentic_rag.ingest.parsers.base import Parser


class UnsupportedFormat(ValueError):
    """No parser is registered for the file's extension."""


class ParserRegistry:
    """Maps file extensions to parsers, ignoring case."""

    def __init__(self) -> None:
        """Create an empty registry."""
        self._parsers: dict[str, Parser] = {}

    def register(self, ext: str, parser: Parser) -> None:
        """Use a parser for an extension, given with its dot, such as ".pdf"."""
        self._parsers[ext.lower()] = parser

    def for_path(self, path: Path) -> Parser:
        """Return the parser for a file.

        Raises:
            UnsupportedFormat: If no parser is registered for the extension.
        """
        try:
            return self._parsers[path.suffix.lower()]
        except KeyError:
            supported = ", ".join(sorted(self._parsers)) or "none"
            raise UnsupportedFormat(
                f"{path.name}: unsupported file format (supported: {supported})"
            ) from None
