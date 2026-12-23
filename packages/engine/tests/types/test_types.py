import pytest
from agentic_rag.types import (
    Block,
    BlockKind,
    Chunk,
    Document,
    IngestResult,
    Namespace,
    ParentChunk,
    SectionNode,
)
from pydantic import BaseModel, TypeAdapter, ValidationError

BLOCK = Block(kind=BlockKind.HEADING, text="Keys", level=1, page=3)
DOCUMENT = Document(
    id="doc-1",
    namespace="btc_101",
    source_name="keys.pdf",
    mime_type="application/pdf",
    blocks=[BLOCK, Block(kind=BlockKind.PARAGRAPH, text="A private key is a number.", slide=2)],
    metadata={"language": "en", "authors": ["A", "B"], "pages": 12},
)
PARENT = ParentChunk(
    id="parent-1", doc_id="doc-1", namespace="btc_101", text="Keys", section="Keys", page=3
)
CHUNK = Chunk(
    id="chunk-1",
    parent_id="parent-1",
    doc_id="doc-1",
    namespace="btc_101",
    text="A private key is a number.",
    kind=BlockKind.PARAGRAPH,
    section="Keys",
    page=3,
    token_count=7,
)
SECTION = SectionNode(
    id="doc-1/keys",
    title="Keys",
    level=1,
    page_start=3,
    page_end=4,
    children=[
        SectionNode(
            id="doc-1/keys/private-keys", title="Private keys", level=2, parent_ids=["parent-1"]
        )
    ],
)
RESULT = IngestResult(
    doc_id="doc-1",
    parents=[PARENT],
    chunks=[CHUNK],
    section_tree=[SECTION],
    stats={"chunks": 1, "seconds": 0.5},
    warnings=["page 4 is empty"],
)


@pytest.mark.parametrize("value", ["", "Bitcoin", "btc/101", "a" * 65])
def test_invalid_namespace_is_rejected(value: str) -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(Namespace).validate_python(value)


@pytest.mark.parametrize("value", ["a", "0_btc-101", "a" * 64])
def test_valid_namespace_is_accepted(value: str) -> None:
    assert TypeAdapter(Namespace).validate_python(value) == value


@pytest.mark.parametrize("model", [DOCUMENT, PARENT, CHUNK])
def test_models_validate_their_namespace(model: BaseModel) -> None:
    with pytest.raises(ValidationError, match="namespace"):
        type(model).model_validate(model.model_dump() | {"namespace": "btc/101"})


def test_chunk_requires_a_parent_id() -> None:
    with pytest.raises(ValidationError, match="parent_id"):
        Chunk.model_validate(CHUNK.model_dump(exclude={"parent_id"}))


@pytest.mark.parametrize(
    "model", [BLOCK, DOCUMENT, PARENT, CHUNK, SECTION, RESULT], ids=lambda m: type(m).__name__
)
def test_model_round_trips_through_json_and_is_frozen(model: BaseModel) -> None:
    assert type(model).model_validate_json(model.model_dump_json()) == model
    with pytest.raises(ValidationError, match="frozen"):
        setattr(model, next(iter(type(model).model_fields)), None)
