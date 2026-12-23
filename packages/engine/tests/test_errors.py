import pytest
from agentic_rag.errors import (
    AgenticRagError,
    BackendUnavailable,
    ConfigError,
    IndexNotFound,
    LlmDisabled,
    StructuredGenerationError,
)


@pytest.mark.parametrize(
    "error",
    [
        AgenticRagError,
        BackendUnavailable,
        ConfigError,
        IndexNotFound,
        LlmDisabled,
        StructuredGenerationError,
    ],
)
def test_every_error_names_its_backend(error: type[AgenticRagError]) -> None:
    with pytest.raises(AgenticRagError, match="no answer") as caught:
        raise error("no answer", backend="qvac")
    assert caught.value.backend == "qvac"

    with pytest.raises(TypeError, match="backend"):
        error("no answer")  # type: ignore[call-arg]


def test_structured_generation_error_keeps_the_details() -> None:
    error = StructuredGenerationError(
        "invalid JSON", backend="qvac", errors=["'answer' is required"], raw="{}"
    )
    assert error.errors == ("'answer' is required",)
    assert error.raw == "{}"
