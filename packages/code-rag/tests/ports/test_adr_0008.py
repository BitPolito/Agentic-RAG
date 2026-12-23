"""The ADR is the source of truth: the code must declare exactly what it declares."""

import ast
import re
from pathlib import Path

import agentic_rag_code

PACKAGE = Path(agentic_rag_code.__file__).parent
ADR = Path(__file__).parents[4] / "docs" / "adr" / "0008-code-graph-store.md"


def classes(source: str) -> dict[str, str]:
    """Map each class to its syntax tree, with docstrings cut to their summary."""
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef):
            for child in ast.walk(node):
                if isinstance(child, ast.ClassDef | ast.FunctionDef) and (
                    doc := ast.get_docstring(child)
                ):
                    child.body[0] = ast.Expr(ast.Constant(doc.splitlines()[0]))
            found[node.name] = ast.dump(node, indent=1)
    return found


def test_code_declares_exactly_what_the_adr_declares() -> None:
    signatures = ADR.read_text(encoding="utf-8").split("## Signatures")[1]
    block = re.search(r"```python\n(.*?)```", signatures, re.DOTALL)
    assert block
    adr = classes(block[1])

    ports = classes((PACKAGE / "ports.py").read_text(encoding="utf-8"))
    types = classes((PACKAGE / "types.py").read_text(encoding="utf-8"))

    assert ports == {"CodeGraphStore": adr.pop("CodeGraphStore")}
    # The extractor adds types of its own, which the ADR does not cover.
    assert {name: types.get(name) for name in adr} == adr
