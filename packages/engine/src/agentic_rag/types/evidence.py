"""EvidencePack v1: the public contract between retrieval and its consumers.

Any change to these fields needs an ADR.
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, computed_field

from agentic_rag.types.document import BlockKind

# What an answer cites. No pack has a billion passages, and int() refuses very long numbers.
CITATION_MARKER = re.compile(r"\[ref_([0-9]{1,9})\]", re.IGNORECASE)
# Between two passages in `EvidencePack.context_block`.
PASSAGE_SEPARATOR = "\n\n---\n\n"


class CitationAnchor(BaseModel):
    """Where a piece of evidence comes from.

    Attributes:
        doc_name: Name of the source document.
        citation_label: Location shown to the reader, such as "p. 45".
        file_path: Source file. Only set on code evidence, like the fields after it.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str
    doc_name: str
    citation_label: str
    section: str | None = None
    page: int | None = None
    slide: int | None = None
    chunk_id: str
    kind: BlockKind
    file_path: str | None = None
    symbol: str | None = None
    line_start: int | None = None
    line_end: int | None = None


class EvidenceChunk(BaseModel):
    """A retrieved passage with its scores and its citation.

    Attributes:
        score: Vector similarity in [0, 1].
        rerank_score: Cross-encoder score. 0.0 means the reranker did not run.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    text: str
    score: float
    rerank_score: float = 0.0
    anchor: CitationAnchor

    @computed_field  # type: ignore[prop-decorator]
    @property
    def similarity_score(self) -> float:
        """Explicit alias for `score`."""
        return self.score


class EvidencePack(BaseModel):
    """Ranked evidence for one query.

    Attributes:
        chunks: Selected chunks, deduplicated and in rank order.
        total_candidates: Number of candidates before deduplication and reranking.
        ordering: `ordering[i]` is the index `chunks[i]` had before ranking.
        deduped_passages: Passages in rank order, ready to be used as LLM context.
        truncated: True when the token budget cut the pack short.
        sources: Unique document names, in rank order.
    """

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["1"] = "1"
    query: str
    task: str | None = None
    chunks: list[EvidenceChunk]
    total_candidates: int
    ordering: list[int]
    deduped_passages: list[str]
    total_tokens_estimate: int = 0
    truncated: bool = False
    sources: list[str] = []

    def context_block(self) -> str:
        """Join the passages for an LLM prompt, numbered with citable [ref_N] markers.

        A marker inside a passage becomes `[ref N]`, so that each number means one passage.
        `deduped_passages` keeps the original text: code that builds its own prompt from it has to
        replace `CITATION_MARKER` too.
        """
        return PASSAGE_SEPARATOR.join(
            f"[ref_{i}] {CITATION_MARKER.sub(lambda marker: marker[0].replace('_', ' '), text)}"
            for i, text in enumerate(self.deduped_passages, start=1)
        )
