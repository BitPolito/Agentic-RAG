"""Splits a document into parent chunks and the smaller children that are searched."""

import re
from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import groupby

from agentic_rag.config import ChunkingConfig
from agentic_rag.ingest.chunking.blocks import split_blocks
from agentic_rag.ports import TokenCounter
from agentic_rag.types import Block, BlockKind, Chunk, Document, ParentChunk

_MIN_TABLE_WORDS = 4
_MIN_WORDS = 3  # "Page 3 of 10" has two
_MAX_CAPTION_SHARE = 0.6
_ATOMIC_KINDS = (BlockKind.TABLE, BlockKind.FORMULA, BlockKind.CODE)
_CAPITALS = "".join(filter(str.isupper, map(chr, range(0x250))))  # Latin, accented included
_SENTENCE_END = re.compile(rf'(?<=[.!?])(?=\s+["“«{_CAPITALS}])')
_FIGURE_CAPTION = re.compile(r"_Figure\s+\d[^_]*_", re.IGNORECASE)
# A word, or two characters of the Chinese and Japanese scripts, which have no spaces.
_CJK = r"[\u3040-\u30ff\u3400-\u9fff]"
_LETTERS = re.compile(rf"{_CJK}{{2}}|(?:(?!{_CJK})[^\W\d_])+")
# Underscores inside a word, as in OP_RETURN, are not emphasis.
_EMPHASIS = re.compile(r"[*`]+|(?<!\w)_+|(?<!_)_+(?!\w)")


@dataclass
class Section:
    """A heading and the parents between it and the next heading.

    Attributes:
        title: Empty for the text before the first heading.
        page_start: Page or slide number, None if the format has neither.
        page_end: Page or slide number of the last parent.
    """

    title: str
    level: int
    page_start: int | None
    page_end: int | None
    parent_ids: list[str]


@dataclass(frozen=True)
class ChunkedDocument:
    """The output of chunking. Text left out of the chunks is listed in `warnings`."""

    parents: list[ParentChunk]
    chunks: list[Chunk]
    sections: list[Section]
    warnings: list[str]


def chunk_document(
    document: Document, counter: TokenCounter, config: ChunkingConfig
) -> ChunkedDocument:
    """Split a document into parents of whole sentences, and each parent into children.

    Tables, formulas and code become one child. A child is cut further when it has more than
    `child_max_tokens`, so none exceeds that limit according to the counter.
    """

    def fits(text: str) -> bool:
        return counter.count(text) <= config.child_max_tokens

    parents: list[ParentChunk] = []
    chunks: list[Chunk] = []
    sections: list[Section] = []
    short: list[str] = []
    captions: list[str] = []
    heading: Block | None = None

    for block in _join_paragraphs(split_blocks(document).blocks):
        page = block.page or block.slide
        if block.kind is BlockKind.HEADING:
            heading = block
            title = _EMPHASIS.sub("", block.text).strip()
            sections.append(Section(title, block.level or 1, page, page, []))
            continue
        text = block.text
        if heading and (heading.page, heading.slide) == (block.page, block.slide):
            text = f"{'#' * (heading.level or 1)} {heading.text}\n\n{text}"
        heading = None

        min_words = _MIN_TABLE_WORDS if block.kind is BlockKind.TABLE else config.child_min_words
        for parent_text in _group_sentences(text, config.parent_words, min_words):
            # Text without spaces has few words but can be long.
            if _word_count(parent_text) < min_words and fits(parent_text) and _is_noise(block):
                short.append(parent_text)
                continue
            if not sections:
                sections.append(Section("", 1, page, page, []))
            section = sections[-1]
            parent = ParentChunk(
                id=f"{document.id}_p{len(parents):04d}",
                doc_id=document.id,
                namespace=document.namespace,
                text=parent_text,
                section=section.title or None,
                page=block.page,
                slide=block.slide,
            )
            parents.append(parent)
            section.parent_ids.append(parent.id)
            section.page_end = page

            pieces = [parent_text]
            if block.kind not in _ATOMIC_KINDS:
                groups = _group_sentences(
                    parent_text, config.child_words, min_words, config.child_overlap
                )
                captions += filter(_is_mostly_captions, groups)
                pieces = [
                    window
                    for group in groups
                    if not _is_mostly_captions(group)
                    for window in _word_windows(group, config.child_max_words, config.child_overlap)
                ]
            texts = [part for piece in pieces for part in _cut_to_fit(piece, fits)]
            chunks += [
                Chunk(
                    id=f"{parent.id}_c{index:04d}",
                    parent_id=parent.id,
                    doc_id=document.id,
                    namespace=document.namespace,
                    text=child_text,
                    kind=block.kind,
                    section=parent.section,
                    page=block.page,
                    slide=block.slide,
                    token_count=counter.count(child_text),
                )
                for index, child_text in enumerate(texts)
            ]

    warnings = [
        f"{label} ({len(texts)}): {', '.join(map(repr, dict.fromkeys(texts)))}"
        for label, texts in (
            ("dropped text that is too short to index", short),
            ("figure captions are not searchable", captions),
        )
        if texts
    ]
    return ChunkedDocument(parents, chunks, sections, warnings)


def _word_count(text: str) -> int:
    return len(text.split())


def _is_noise(block: Block) -> bool:
    """Tell a page number or a similar label from a short text, by the words without digits."""
    needed = 1 if block.kind in (BlockKind.CODE, BlockKind.FORMULA) else _MIN_WORDS
    return len(_LETTERS.findall(block.text)) < needed


def _is_mostly_captions(text: str) -> bool:
    captions = sum(len(match[0]) for match in _FIGURE_CAPTION.finditer(text))
    return captions > len(text) * _MAX_CAPTION_SHARE


def _join_paragraphs(blocks: Iterable[Block]) -> Iterator[Block]:
    """Join consecutive paragraphs on the same page: a short one is not worth a chunk."""
    for (kind, _, _), group in groupby(blocks, lambda block: (block.kind, block.page, block.slide)):
        if kind is BlockKind.PARAGRAPH:
            first, *others = group
            text = "\n\n".join([first.text, *(block.text for block in others)])
            yield first.model_copy(update={"text": text})
        else:
            yield from group


def _group_sentences(text: str, max_words: int, min_words: int, overlap: int = 0) -> list[str]:
    """Group sentences up to max_words, repeating up to `overlap` words before each group.

    A group can be longer when one sentence is, or to avoid leaving fewer than min_words.
    """
    sentences = _SENTENCE_END.split(text)
    counts = [_word_count(sentence) for sentence in sentences]
    groups: list[tuple[int, int]] = []
    start = 0
    words = 0
    for index, count in enumerate(counts):
        if words >= min_words and words + count > max_words:
            groups.append((start, index))
            start, words = index, 0
            while start > 0 and words + counts[start - 1] <= overlap:
                start -= 1
                words += counts[start]
        words += count
    if groups and words < min_words:
        start, _ = groups.pop()
    groups.append((start, len(sentences)))
    return ["".join(sentences[start:end]).strip() for start, end in groups]


def _word_windows(text: str, max_words: int, overlap: int) -> list[str]:
    words = list(re.finditer(r"\S+", text))
    if len(words) <= max_words:
        return [text]
    return [
        text[words[first].start() : words[min(first + max_words, len(words)) - 1].end()]
        for first in range(0, len(words) - overlap, max_words - overlap)
    ]


def _cut_to_fit(text: str, fits: Callable[[str], bool]) -> list[str]:
    """Cut a text that does not fit at line ends, else between words, else between characters."""
    if fits(text):
        return [text]

    ends: list[int] = []
    end = 0
    for line in text.splitlines(keepends=True):
        for word in [line] if fits(line.strip()) else re.findall(r"\s*\S+\s*", line):
            for part in [word] if fits(word.strip()) else word:
                end += len(part)
                ends.append(end)

    parts: list[str] = []
    start = first = 0
    while first < len(ends):
        # Look close to the start, so that the counter never reads the whole text again.
        reach = first + 1
        while reach < len(ends) and fits(text[start : ends[reach - 1]].strip()):
            reach = min(first + 2 * (reach - first), len(ends))
        cut = bisect_left(
            ends, True, first, reach, key=lambda end: not fits(text[start:end].strip())
        )
        if cut == first:
            raise ValueError("child_max_tokens is too low for a single character")
        parts.append(text[start : ends[cut - 1]].strip())
        start, first = ends[cut - 1], cut
    return [part for part in parts if part]
