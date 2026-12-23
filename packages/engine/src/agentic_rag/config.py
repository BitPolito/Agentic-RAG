"""Engine configuration, read from ``ARAG_*`` variables when it is instantiated."""

import math
from typing import Literal, Self

from pydantic import BaseModel, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ParsingConfig(BaseModel):
    """Largest file that a parser accepts. The size of the file itself is for the caller to check.

    Attributes:
        max_unpacked_mb: Total size of the parts of an Office file, which is a ZIP archive.
        max_parts: Number of parts of an Office file.
        max_pages: Pages of a PDF or slides of a presentation.
    """

    max_unpacked_mb: int = 200
    max_parts: int = 5000
    max_pages: int = 5000


class ChunkingConfig(BaseModel):
    """Parent and child chunk sizes, in words unless the name says tokens."""

    parent_words: int = 1200
    child_words: int = 150
    child_overlap: int = 30
    child_min_words: int = 25
    child_max_words: int = 350
    child_max_tokens: int = 400

    @model_validator(mode="after")
    def _overlap_leaves_room_for_new_words(self) -> Self:
        if not 0 <= self.child_overlap < min(self.child_words, self.child_max_words):
            raise ValueError("child_overlap must be less than child_words and child_max_words")
        return self


class RetrievalConfig(BaseModel):
    """Candidate pool, fusion and diversity settings.

    Attributes:
        fusion: "weighted" adds the scores of both searches with the two weights, "rrf" is
            reciprocal rank fusion, which reads only the ranks and `rrf_k`.
    """

    retrieve_k: int = 20
    top_k: int = 5
    dense_weight: float = 0.6
    lexical_weight: float = 0.4
    mmr_lambda: float = 0.6
    rrf_k: int = 60
    fusion: Literal["weighted", "rrf"] = "weighted"

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> Self:
        if not math.isclose(self.dense_weight + self.lexical_weight, 1.0):
            raise ValueError("dense_weight + lexical_weight must equal 1")
        return self


class EvidenceConfig(BaseModel):
    """Evidence pack budget."""

    max_evidence: int = 6
    max_tokens: int = 2000


class GenerationConfig(BaseModel):
    """Generation settings; no field is defined yet."""


class EngineConfig(BaseSettings):
    """Complete engine configuration, passed to components by constructor.

    Nested fields are set with a double underscore, for example
    ``ARAG_RETRIEVAL__TOP_K=7``.
    """

    model_config = SettingsConfigDict(env_prefix="ARAG_", env_nested_delimiter="__")

    parsing: ParsingConfig = ParsingConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    evidence: EvidenceConfig = EvidenceConfig()
    generation: GenerationConfig = GenerationConfig()
