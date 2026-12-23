import re
from pathlib import Path

import agentic_rag
import pytest
from agentic_rag.config import ChunkingConfig, EngineConfig, RetrievalConfig
from pydantic import ValidationError


def test_defaults_match_academy() -> None:
    assert EngineConfig().model_dump() == {
        "parsing": {"max_unpacked_mb": 200, "max_parts": 5000, "max_pages": 5000},
        "chunking": {
            "parent_words": 1200,
            "child_words": 150,
            "child_overlap": 30,
            "child_min_words": 25,
            "child_max_words": 350,
            "child_max_tokens": 400,
        },
        "retrieval": {
            "retrieve_k": 20,
            "top_k": 5,
            "dense_weight": 0.6,
            "lexical_weight": 0.4,
            "mmr_lambda": 0.6,
            "rrf_k": 60,
            "fusion": "weighted",
        },
        "evidence": {"max_evidence": 6, "max_tokens": 2000},
        "generation": {},
    }


def test_environment_overrides_a_nested_field(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARAG_RETRIEVAL__TOP_K", "7")

    assert EngineConfig().retrieval == RetrievalConfig(top_k=7)


def test_weights_that_do_not_sum_to_one_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARAG_RETRIEVAL__DENSE_WEIGHT", "0.7")

    with pytest.raises(ValidationError, match=r"dense_weight \+ lexical_weight must equal 1"):
        EngineConfig()


def test_no_module_reads_the_environment_directly() -> None:
    sources = list(Path(agentic_rag.__file__).parent.rglob("*.py"))
    assert sources

    offenders = [
        str(path)
        for path in sources
        if re.search(r"\b(getenv|environb?)\b", path.read_text(encoding="utf-8"))
    ]

    assert offenders == []


def test_an_unknown_fusion_method_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARAG_RETRIEVAL__FUSION", "rff")

    with pytest.raises(ValidationError, match="fusion"):
        EngineConfig()


@pytest.mark.parametrize("limit", ["child_words", "child_max_words"])
def test_an_overlap_that_leaves_no_room_for_new_words_is_rejected(limit: str) -> None:
    ChunkingConfig.model_validate({limit: 31, "child_overlap": 30})

    with pytest.raises(ValidationError, match="child_overlap must be less than"):
        ChunkingConfig.model_validate({limit: 30, "child_overlap": 30})
