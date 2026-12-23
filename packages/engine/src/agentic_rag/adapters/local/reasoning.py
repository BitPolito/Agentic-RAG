"""Removes the reasoning that a model writes before its answer."""

from collections.abc import Generator, Iterable

OPEN = "<think>"
CLOSE = "</think>"


def without_reasoning(pieces: Iterable[str]) -> Generator[str, None, None]:
    """Yield the answer without the `<think>` block and the blank lines around it."""
    pieces = iter(pieces)
    held = ""
    for piece in pieces:
        held += piece
        answer = held.lstrip()
        if answer.startswith(OPEN):
            answer = answer.partition(CLOSE)[2].lstrip()
        elif OPEN.startswith(answer):
            # A tag can arrive split between two pieces.
            continue
        if answer:
            yield answer
            yield from pieces
            return
    if not held.lstrip().startswith(OPEN):
        yield held
