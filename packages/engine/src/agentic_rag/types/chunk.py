"""Retrieval units: small chunks to search and the larger parents that give them context."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_rag.types.document import BlockKind, Namespace


class ParentChunk(BaseModel):
    """A passage large enough to give the LLM context for the chunks it contains."""

    model_config = ConfigDict(frozen=True)

    id: str
    doc_id: str
    namespace: Namespace
    text: str
    section: str | None = None
    page: int | None = None
    slide: int | None = None


class Chunk(BaseModel):
    """A passage that is embedded and searched.

    Attributes:
        parent_id: Id of the enclosing `ParentChunk`. Never derive it from `id`.
        line_start: First line in the source file, 1-based. Only set on code, with `line_end`.
        line_end: Last line, included.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    parent_id: str
    doc_id: str
    namespace: Namespace
    text: str
    kind: BlockKind
    section: str | None = None
    page: int | None = None
    slide: int | None = None
    token_count: int
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _lines_are_a_range(self) -> Self:
        if self.line_start is None and self.line_end is None:
            return self
        if self.line_start is None or self.line_end is None or self.line_start > self.line_end:
            raise ValueError("line_start and line_end must be a range, or both None")
        return self
