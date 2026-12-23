"""Strict citations: evidence before the answer, and a check of what the answer cites."""

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from agentic_rag.types import EvidenceChunk, EvidencePack

# No pack has a billion passages, and int() refuses very long numbers.
_CITATION = re.compile(r"\[ref_([0-9]{1,9})\]", re.IGNORECASE)
_UNFINISHED = re.compile(r"\[(?:r(?:e(?:f(?:_[0-9]{0,9})?)?)?)?\Z", re.IGNORECASE)


class NoEvidence(ValueError):
    """The pack has nothing to cite, so the model must not be asked."""


@dataclass(frozen=True)
class Citation:
    """A `[ref_N]` marker. Its number may refer to nothing.

    Attributes:
        marker: The marker as the model wrote it.
    """

    number: int
    marker: str


@dataclass(frozen=True)
class CheckedAnswer:
    """What an answer cites.

    Attributes:
        cited: Chunks of the pack, in the order of their first citation.
        unknown: Numbers cited that are not in the pack.
    """

    cited: list[EvidenceChunk]
    unknown: list[int]

    @property
    def is_grounded(self) -> bool:
        """Tell whether the answer has a valid citation. Do not show it as sourced if not."""
        return bool(self.cited)


def format_context(pack: EvidencePack) -> str:
    """Return the passages labelled `[ref_N]`, for the prompt.

    Raises:
        NoEvidence: If the pack has no text.
    """
    if not any(passage.strip() for passage in pack.deduped_passages):
        raise NoEvidence("the evidence pack is empty")
    return pack.context_block()


def parse_citations(pieces: Iterable[str]) -> Iterator[str | Citation]:
    """Split an answer into text and citations, as its pieces arrive.

    A marker cut between two pieces is held back until it is complete. Joining the texts and
    the markers gives the answer back. For a complete answer pass a list with one piece.
    """
    pending = ""
    for piece in pieces:
        text = pending + piece
        unfinished = _UNFINISHED.search(text)
        end = unfinished.start() if unfinished else len(text)
        pending = text[end:]
        start = 0
        for match in _CITATION.finditer(text, 0, end):
            if match.start() > start:
                yield text[start : match.start()]
            yield Citation(int(match[1]), match[0])
            start = match.end()
        if end > start:
            yield text[start:end]
    if pending:
        yield pending


def check_citations(answer: str, pack: EvidencePack) -> CheckedAnswer:
    """Match the citations of a complete answer with the chunks of its pack."""
    parts = parse_citations([answer])
    numbers = dict.fromkeys(part.number for part in parts if isinstance(part, Citation))
    known = range(1, len(pack.chunks) + 1)
    return CheckedAnswer(
        cited=[pack.chunks[number - 1] for number in numbers if number in known],
        unknown=[number for number in numbers if number not in known],
    )
