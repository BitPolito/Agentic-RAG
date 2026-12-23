from pathlib import Path

import pytest
from agentic_rag.eval.golden import GoldenQuery, load_golden

FIXTURES = Path(__file__).parent / "golden"


def test_valid_file_is_loaded_in_order() -> None:
    assert load_golden(FIXTURES / "valid.jsonl") == [
        GoldenQuery(
            id="q1",
            query="What is a UTXO?",
            relevant_ids=["sec-1", "sec-2"],
            relevance={"sec-1": 2, "sec-2": 1},
            ground_truth="An unspent transaction output.",
            keywords=["UTXO"],
            category="what",
        ),
        GoldenQuery(id="q2", query="How does mining work?", relevant_ids=["sec-3"]),
    ]


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("duplicate_id", "duplicate id 'q1'"),
        ("empty_relevant_ids", "relevant_ids"),
        ("missing_query", "query"),
        ("malformed_json", "Invalid JSON"),
    ],
)
def test_invalid_file_is_rejected(name: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_golden(FIXTURES / f"{name}.jsonl")
