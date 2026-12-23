"""Outcome of ingesting one document."""

from pydantic import BaseModel, ConfigDict, Field

from agentic_rag.types.chunk import Chunk, ParentChunk


class SectionNode(BaseModel):
    """A heading in the section tree, with the ids of the parent chunks under it."""

    model_config = ConfigDict(frozen=True)

    title: str
    level: int
    children: list["SectionNode"] = Field(default_factory=list)
    parent_ids: list[str] = Field(default_factory=list)


class IngestResult(BaseModel):
    """Everything produced by ingesting one document.

    Attributes:
        section_tree: Top-level sections, in document order.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str
    parents: list[ParentChunk]
    chunks: list[Chunk]
    section_tree: list[SectionNode] = Field(default_factory=list)
    stats: dict[str, int | float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
