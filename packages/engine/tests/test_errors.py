import copy
import pickle
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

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


@pytest.mark.parametrize(
    "copied", [lambda error: pickle.loads(pickle.dumps(error)), lambda error: copy.copy(error)]
)
def test_errors_survive_pickling_and_copying(
    copied: Callable[[AgenticRagError], AgenticRagError],
) -> None:
    for kind in (AgenticRagError, BackendUnavailable, ConfigError, IndexNotFound, LlmDisabled):
        error = copied(kind("no answer", backend="qvac"))
        assert (type(error), str(error), error.backend) == (kind, "no answer", "qvac")

    details = copied(
        StructuredGenerationError("invalid JSON", backend="qvac", errors=["missing"], raw="{}")
    )
    assert isinstance(details, StructuredGenerationError)
    assert (str(details), details.backend) == ("invalid JSON", "qvac")
    assert (details.errors, details.raw) == (("missing",), "{}")


def unavailable() -> None:
    raise BackendUnavailable("down", backend="qvac")


def test_an_error_of_a_worker_process_reaches_the_caller() -> None:
    with ProcessPoolExecutor(1) as pool, pytest.raises(BackendUnavailable, match="down") as caught:
        pool.submit(unavailable).result(timeout=30)
    assert caught.value.backend == "qvac"
