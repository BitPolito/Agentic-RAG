"""Outcome of ingesting one document."""

from pydantic import BaseModel, ConfigDict, Field

from agentic_rag.types.chunk import Chunk, ParentChunk


class SectionNode(BaseModel):
    """A heading in the section tree, with the ids of the parent chunks under it.

    Attributes:
        id: Built from the document id and the titles that lead to the section, for example
            "doc/mining/proof-of-work", so that golden sets can refer to it.
        title: Empty for the text before the first heading.
        page_start: Page or slide number, None if the format has neither.
        page_end: Last page or slide of the section, subsections included.
        parent_ids: Excludes the parents of the subsections.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    level: int
    page_start: int | None = None
    page_end: int | None = None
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
