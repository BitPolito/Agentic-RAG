"""Splits Markdown text into typed blocks."""

import re
from collections.abc import Iterator
from typing import cast

from pydantic import JsonValue

from agentic_rag.types import Block, BlockKind, Document

# One pattern for both, so that "$$" inside a code fence is not read as a formula.
_ATOMIC = re.compile(r"(?P<code>```.*?```)|(?P<formula>\$\$.+?\$\$)", re.DOTALL)
_HEADING = re.compile(r"(#{1,4})\s+(\S.*)")

# Headings that PDF extraction makes out of running headers and page labels.
_SPURIOUS_HEADING = re.compile(
    r"\d+(?:\s+(?:[A-Z]\s+)+[A-Z]+)?"  # "32", "34 T H E B O O K"
    r"|(?:[a-z]+\s+)?(?:[A-Z]\s+){3,}[A-Z]+"  # "P R O L O G U E", "viii C O N T E N T S"
    r"|[ivxlcdm]+"  # "xiv"
    r"|(?:\s*~~[^~]*~~)+"  # "~~k~~", a decorative ornament
)


def split_blocks(document: Document) -> Document:
    """Split the paragraph blocks of a document into headings, tables, formulas, code and text.

    Blocks that the parser already gave another kind are kept as they are. Headings that
    look like running headers are dropped and listed in `metadata["warnings"]`.
    """
    dropped: list[str] = []
    blocks: list[Block] = []
    for block in document.blocks:
        if block.kind is not BlockKind.PARAGRAPH:
            blocks.append(block)
            continue
        for kind, text, level in _split_text(block.text, dropped):
            blocks.append(block.model_copy(update={"kind": kind, "text": text, "level": level}))

    metadata = document.metadata
    if dropped:
        examples = ", ".join(repr(text) for text in dict.fromkeys(dropped))
        warnings = cast("list[JsonValue]", metadata.get("warnings", []))
        warning = f"dropped headings that look like running headers ({len(dropped)}): {examples}"
        metadata = {**metadata, "warnings": [*warnings, warning]}
    return document.model_copy(update={"blocks": blocks, "metadata": metadata})


def _split_text(text: str, dropped: list[str]) -> Iterator[tuple[BlockKind, str, int | None]]:
    position = 0
    for match in _ATOMIC.finditer(text):
        yield from _split_lines(text[position : match.start()], dropped)
        yield BlockKind(cast("str", match.lastgroup)), match.group(), None
        position = match.end()
    yield from _split_lines(text[position:], dropped)


def _split_lines(text: str, dropped: list[str]) -> Iterator[tuple[BlockKind, str, int | None]]:
    kind = BlockKind.PARAGRAPH
    lines: list[str] = []

    def flush() -> Iterator[tuple[BlockKind, str, int | None]]:
        if content := "".join(lines).strip():
            yield kind, content, None
        lines.clear()

    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if heading := _HEADING.fullmatch(stripped):
            title = heading[2]
            if _SPURIOUS_HEADING.fullmatch(title):
                dropped.append(title)
                continue
            yield from flush()
            yield BlockKind.HEADING, title, len(heading[1])
            continue
        line_kind = BlockKind.TABLE if stripped.startswith("|") else BlockKind.PARAGRAPH
        if line_kind is not kind:
            yield from flush()
            kind = line_kind
        lines.append(line)
    yield from flush()
