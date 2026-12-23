"""Parsed documents: the output of parsing and the input of chunking."""

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints

Namespace = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
"""Slug that isolates one corpus from another."""


class BlockKind(StrEnum):
    """Type of content a block or chunk holds."""

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    FORMULA = "formula"
    CODE = "code"
    LIST = "list"
    FIGURE_CAPTION = "figure_caption"


class Block(BaseModel):
    """One atomic content unit, in plain text.

    Attributes:
        level: Heading depth, 1 being the top level. Only set on headings.
        page: 1-indexed page number.
        slide: 1-indexed slide number.
    """

    model_config = ConfigDict(frozen=True)

    kind: BlockKind
    text: str
    level: int | None = None
    page: int | None = None
    slide: int | None = None


class Document(BaseModel):
    """A source file after parsing, as an ordered list of blocks."""

    model_config = ConfigDict(frozen=True)

    id: str
    namespace: Namespace
    source_name: str
    mime_type: str
    blocks: list[Block] = Field(default_factory=list)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
