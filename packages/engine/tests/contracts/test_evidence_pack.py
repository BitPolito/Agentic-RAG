import json
from pathlib import Path
from typing import Any

import pytest
from agentic_rag.types import BlockKind, CitationAnchor, EvidenceChunk, EvidencePack

HERE = Path(__file__).parent
SNAPSHOT = json.loads((HERE / "evidence_pack.v1.json").read_text(encoding="utf-8"))
# Expected output produced by EvidencePack.context_block() in bitcoin-academy@b78d661.
ACADEMY_CASES = json.loads((HERE / "academy_context_block.json").read_text(encoding="utf-8"))


def make_pack(passages: list[str]) -> EvidencePack:
    chunks = [
        EvidenceChunk(
            chunk_id=f"c{i}",
            text=text,
            score=0.8,
            anchor=CitationAnchor(
                doc_id="doc-1",
                doc_name="keys.pdf",
                citation_label="p. 3",
                page=3,
                chunk_id=f"c{i}",
                kind=BlockKind.PARAGRAPH,
            ),
        )
        for i, text in enumerate(passages)
    ]
    return EvidencePack(
        query="What is a UTXO?",
        chunks=chunks,
        total_candidates=len(chunks),
        ordering=list(range(len(chunks))),
        deduped_passages=passages,
    )


def test_schema_matches_the_v1_snapshot() -> None:
    assert EvidencePack.model_json_schema() == SNAPSHOT


@pytest.mark.parametrize("case", ACADEMY_CASES)
def test_context_block_matches_academy(case: dict[str, Any]) -> None:
    assert make_pack(case["passages"]).context_block() == case["context_block"]


def test_serialized_pack_keeps_the_similarity_score_alias_and_round_trips() -> None:
    # model_json_schema() omits computed fields, so the snapshot cannot cover this one.
    pack = make_pack(["A UTXO is an unspent transaction output."])
    assert pack.model_dump()["chunks"][0]["similarity_score"] == 0.8
    assert EvidencePack.model_validate_json(pack.model_dump_json()) == pack
