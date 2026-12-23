"""Golden sets: queries annotated with the ids a retriever should return."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class GoldenQuery(BaseModel):
    """One annotated query.

    Attributes:
        relevant_ids: Ids of the relevant chunks or sections.
        relevance: Graded relevance by id, used by nDCG.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    query: str
    relevant_ids: list[str] = Field(min_length=1)
    relevance: dict[str, int] | None = None
    ground_truth: str | None = None
    keywords: list[str] = Field(default_factory=list)
    category: str | None = None


def load_golden(path: Path) -> list[GoldenQuery]:
    """Load a golden set from a JSONL file with one query per line.

    Raises:
        ValueError: If a line is not a valid query or an id appears twice.
    """
    queries: dict[str, GoldenQuery] = {}
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            query = GoldenQuery.model_validate_json(line)
            if query.id in queries:
                raise ValueError(f"{path}: duplicate id {query.id!r}")
            queries[query.id] = query
    return list(queries.values())
