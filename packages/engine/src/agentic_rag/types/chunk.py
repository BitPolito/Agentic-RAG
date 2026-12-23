"""Retrieval units: small chunks to search and the larger parents that give them context."""

from pydantic import BaseModel, ConfigDict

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
