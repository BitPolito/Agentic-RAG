from pathlib import Path

import pytest
from agentic_rag.ingest.parsers.registry import ParserRegistry, UnsupportedFormat
from agentic_rag.types import Document


class StubParser:
    def parse(self, path: Path) -> Document:
        return Document(id="d", namespace="n", source_name=path.name, mime_type="text/plain")


@pytest.mark.parametrize("name", ["notes.pdf", "NOTES.PDF", "v1.2.pdf"])
def test_parser_is_found_by_extension(name: str) -> None:
    registry = ParserRegistry()
    parser = StubParser()
    registry.register(".pdf", parser)

    assert registry.for_path(Path(name)) is parser


@pytest.mark.parametrize("name", ["notes.odt", "notes"])
def test_unknown_extension_raises_without_leaking_the_path(name: str) -> None:
    registry = ParserRegistry()
    registry.register(".pdf", StubParser())

    with pytest.raises(UnsupportedFormat, match=name) as error:
        registry.for_path(Path("/home/alice") / name)

    assert "alice" not in str(error.value)


def test_registries_do_not_share_state() -> None:
    ParserRegistry().register(".pdf", StubParser())

    with pytest.raises(UnsupportedFormat):
        ParserRegistry().for_path(Path("notes.pdf"))
