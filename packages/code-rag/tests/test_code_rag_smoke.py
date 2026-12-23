import tomllib
from pathlib import Path

import agentic_rag_code


def test_the_version_is_the_one_of_the_package() -> None:
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    assert agentic_rag_code.__version__ == project["version"]
