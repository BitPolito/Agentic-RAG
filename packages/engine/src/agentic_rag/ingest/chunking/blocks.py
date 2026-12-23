"""Splits Markdown text into typed blocks."""

import re
from collections.abc import Iterator
from typing import cast

from agentic_rag.types import Block, BlockKind, Document

# One pattern for both, so that "$$" inside a code fence is not read as a formula.
_ATOMIC = re.compile(r"(?P<code>```.*?```)|(?P<formula>\$\$.+?\$\$)", re.DOTALL)
_HEADING = re.compile(r"(#{1,4})\s+(\S.*)")


def split_blocks(document: Document) -> Document:
    """Split the paragraph blocks of a document into headings, tables, formulas, code and text.

    Blocks that the parser already gave another kind are kept as they are.
    """
    blocks: list[Block] = []
    for block in document.blocks:
        if block.kind is not BlockKind.PARAGRAPH:
            blocks.append(block)
            continue
        for kind, text, level in _split_text(block.text):
            blocks.append(block.model_copy(update={"kind": kind, "text": text, "level": level}))
    return document.model_copy(update={"blocks": blocks})


def _split_text(text: str) -> Iterator[tuple[BlockKind, str, int | None]]:
    position = 0
    for match in _ATOMIC.finditer(text):
        yield from _split_lines(text[position : match.start()])
        yield BlockKind(cast("str", match.lastgroup)), match.group(), None
        position = match.end()
    yield from _split_lines(text[position:])


def _split_lines(text: str) -> Iterator[tuple[BlockKind, str, int | None]]:
    kind = BlockKind.PARAGRAPH
    lines: list[str] = []

    def flush() -> Iterator[tuple[BlockKind, str, int | None]]:
        if content := "".join(lines).strip():
            yield kind, content, None
        lines.clear()

    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if heading := _HEADING.fullmatch(stripped):
            yield from flush()
            yield BlockKind.HEADING, heading[2], len(heading[1])
            continue
        line_kind = BlockKind.TABLE if stripped.startswith("|") else BlockKind.PARAGRAPH
        if line_kind is not kind:
            yield from flush()
            kind = line_kind
        lines.append(line)
    yield from flush()
