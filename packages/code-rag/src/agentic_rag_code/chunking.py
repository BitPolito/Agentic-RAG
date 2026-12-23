"""Turns the symbols of a file into chunks to search and parents to show (ADR-0010)."""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping

from agentic_rag.ports import TokenCounter
from agentic_rag.types import (
    BlockKind,
    Chunk,
    CitationAnchor,
    IngestResult,
    Namespace,
    ParentChunk,
)

from agentic_rag_code.types import FileSymbols, ParsedSymbol, SymbolKind, symbol_id


def chunk_file(
    file: FileSymbols,
    source: str,
    cuts: Mapping[int, int],
    *,
    repo: Namespace,
    namespace: Namespace,
    counter: TokenCounter,
    max_tokens: int,
) -> IngestResult:
    r"""Make one parent for each symbol, and chunks that cover every line of code.

    A function is one chunk, together with the functions inside it, which also have their own. A
    class or a module has chunks for the lines that are in none of its symbols. A chunk is a run of
    lines, joined by `\n`, without the blank ones at both ends.

    A chunk over `max_tokens` is cut between statements, at the outermost level it reaches. A
    statement that is too long by itself is cut at the end of a line, and a line that is too long
    becomes several chunks with the same line number. Both are listed in `warnings`.

    Args:
        file: What `extract` returned for this source.
        source: The text that was given to `extract`.
        cuts: Lines where a new chunk can start, with their depth, as `statement_lines` of the
            parser returns them.
        repo: First part of the symbol ids (ADR-0008).
        namespace: Where the chunks will be stored.
        counter: It must count like the embedder.
        max_tokens: Longest chunk the embedder accepts.

    Raises:
        ValueError: If a single character is over `max_tokens`.
    """
    lines = source.split("\n")
    parents: list[ParentChunk] = []
    chunks: list[Chunk] = []
    broken: set[int] = set()
    inner: defaultdict[str | None, list[ParsedSymbol]] = defaultdict(list)
    for symbol in file.symbols:
        inner[symbol.parent].append(symbol)

    def fits(text: str) -> bool:
        return counter.count(text) <= max_tokens

    for symbol in file.symbols:
        id_ = symbol_id(repo, file.path, symbol.qualified_name)
        text = "\n".join(lines[symbol.line_start - 1 : symbol.line_end])
        parents.append(ParentChunk(id=id_, doc_id=file.path, namespace=namespace, text=text))
        pieces = [
            piece
            for first, last in _own_lines(symbol, inner[symbol.qualified_name])
            for piece in _split(lines, first, last, cuts, fits, broken)
        ]
        chunks += [
            Chunk(
                id=f"{id_}@{index}",
                parent_id=id_,
                doc_id=file.path,
                namespace=namespace,
                text=text,
                kind=BlockKind.CODE,
                token_count=counter.count(text),
                line_start=first,
                line_end=last,
            )
            for index, (first, last, text) in enumerate(pieces)
        ]

    warnings = []
    if broken:
        where = ", ".join(map(str, sorted(broken)))
        warnings.append(f"statements over {max_tokens} tokens are cut at lines {where}")
    return IngestResult(doc_id=file.path, parents=parents, chunks=chunks, warnings=warnings)


def code_anchor(chunk: Chunk) -> CitationAnchor:
    """Cite a chunk of `chunk_file` by file, symbol and lines, for `EvidencePackBuilder`."""
    lines = f"{chunk.line_start}"
    if chunk.line_end != chunk.line_start:
        lines += f"-{chunk.line_end}"
    return CitationAnchor(
        doc_id=chunk.doc_id,
        doc_name=chunk.doc_id,
        citation_label=f"{chunk.doc_id}:{lines}",
        chunk_id=chunk.id,
        kind=chunk.kind,
        file_path=chunk.doc_id,
        symbol=chunk.parent_id,
        line_start=chunk.line_start,
        line_end=chunk.line_end,
    )


def _own_lines(symbol: ParsedSymbol, inner: list[ParsedSymbol]) -> Iterator[tuple[int, int]]:
    """Return the runs of lines to index for a symbol, given the symbols right inside it."""
    first = symbol.line_start
    if symbol.kind in (SymbolKind.MODULE, SymbolKind.CLASS):
        for child in inner:
            yield first, child.line_start - 1
            first = child.line_end + 1
    yield first, symbol.line_end


def _split(
    lines: list[str],
    first: int,
    last: int,
    cuts: Mapping[int, int],
    fits: Callable[[str], bool],
    broken: set[int],
) -> Iterator[tuple[int, int, str]]:
    """Cut a run of lines into texts that fit, and add to `broken` the cuts inside a statement."""
    while first <= last:
        line = lines[first - 1]
        if not line.strip():
            first += 1
            continue
        if not fits(line):
            broken.add(first)
            yield from ((first, first, piece) for piece in _halve(line, fits))
            first += 1
            continue

        # Look close to the start, so that the counter never reads the whole file again.
        end, step = first, 1
        while end < last and fits("\n".join(lines[first - 1 : min(end + step, last)])):
            end = min(end + step, last)
            step *= 2
        longer = range(end + 1, min(end + step, last))
        end += bisect_left(
            longer, True, key=lambda end: not fits("\n".join(lines[first - 1 : end]))
        )
        following = end + 1
        if end < last:
            # The outermost cut, and among those the last. Without any, the last line that fits.
            reachable = [line for line in range(first + 1, end + 2) if line in cuts]
            if reachable:
                following = min(reachable, key=lambda line: (cuts[line], -line))
            else:
                broken.add(following)

        end = following - 1
        while not lines[end - 1].strip():
            end -= 1
        yield first, end, "\n".join(lines[first - 1 : end])
        first = following


def _halve(text: str, fits: Callable[[str], bool]) -> list[str]:
    if fits(text):
        return [text]
    if len(text) == 1:
        raise ValueError("max_tokens is too low for a single character")
    middle = len(text) // 2
    return _halve(text[:middle], fits) + _halve(text[middle:], fits)
