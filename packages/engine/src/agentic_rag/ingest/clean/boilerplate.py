"""Removes the lines that repeat across the pages of a document."""

import re
from collections import Counter
from collections.abc import Sequence
from typing import cast

from pydantic import JsonValue

from agentic_rag.ingest.clean.rules import CleaningRule, apply_rules
from agentic_rag.types import Block, Document

_MIN_PAGES = 5
_MIN_PAGE_SHARE = 0.3
_MIN_LINE_LENGTH = 4


def detect_boilerplate(document: Document) -> set[str]:
    """Find lines, such as headers and footers, that are on at least 30% of the pages.

    Finds nothing in documents with fewer than 5 pages or slides, or without page numbers.
    """
    # shortcut: blank pages at the end are not counted, use the parser's count if it matters.
    page_count = max((_page(block) for block in document.blocks), default=0)
    if page_count < _MIN_PAGES:
        return set()

    lines = {
        (_page(block), line.strip())
        for block in document.blocks
        for line in block.text.splitlines()
    }
    counts = Counter(line for _, line in lines if len(line) >= _MIN_LINE_LENGTH)
    return {line for line, count in counts.items() if count >= page_count * _MIN_PAGE_SHARE}


def clean_document(document: Document, rules: Sequence[CleaningRule] = ()) -> Document:
    """Apply the rules, then remove boilerplate and extra blank lines from every block.

    Blocks left empty are dropped. Removed text is listed in `metadata["warnings"]`.
    """
    boilerplate = detect_boilerplate(document)
    matched: list[str] = []
    repeated: list[str] = []
    blocks: list[Block] = []
    for block in document.blocks:
        text, found = apply_rules(block.text, rules)
        matched += found
        lines = text.splitlines()
        repeated += [line.strip() for line in lines if line.strip() in boilerplate]
        text = "\n".join(line for line in lines if line.strip() not in boilerplate)
        if text := re.sub(r"\n{3,}", "\n\n", text).strip():
            blocks.append(block.model_copy(update={"text": text}))

    warnings = [
        f"{label} ({len(removed)}): {', '.join(map(repr, dict.fromkeys(removed)))}"
        for label, removed in (
            ("cleaning rules removed or replaced text", matched),
            ("removed lines repeated across pages", repeated),
        )
        if removed
    ]
    metadata = document.metadata
    if warnings:
        previous = cast("list[JsonValue]", metadata.get("warnings", []))
        metadata = {**metadata, "warnings": [*previous, *warnings]}
    return document.model_copy(update={"blocks": blocks, "metadata": metadata})


def _page(block: Block) -> int:
    return block.page or block.slide or 0
