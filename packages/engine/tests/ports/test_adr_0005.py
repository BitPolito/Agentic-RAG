"""The ADR is the source of truth: the code must declare exactly what it declares."""

import ast
import re
from pathlib import Path

import agentic_rag
from agentic_rag import ports, types

PACKAGE = Path(agentic_rag.__file__).parent
ADR = Path(__file__).parents[4] / "docs" / "adr" / "0005-port-signatures.md"


def declarations(source: str) -> dict[str, str]:
    """Map each class or type alias to its syntax tree, with docstrings cut to their summary."""
    found = {}
    for node in ast.parse(source).body:
        for child in ast.walk(node):
            if isinstance(child, ast.ClassDef | ast.FunctionDef) and (
                doc := ast.get_docstring(child)
            ):
                child.body[0] = ast.Expr(ast.Constant(doc.splitlines()[0]))
        if isinstance(node, ast.ClassDef):
            found[node.name] = ast.dump(node, indent=1)
        elif isinstance(node, ast.AnnAssign):
            found[ast.unparse(node.target)] = ast.dump(node, indent=1)
    return found


def adr_declarations() -> dict[str, str]:
    signatures = ADR.read_text(encoding="utf-8").split("## Signatures")[1]
    block = re.search(r"```python\n(.*?)```", signatures, re.DOTALL)
    assert block
    return declarations(block[1])


def test_code_declares_exactly_what_the_adr_declares() -> None:
    code: dict[str, str] = {}
    for path in [*(PACKAGE / "ports").glob("*.py"), PACKAGE / "errors.py"]:
        code |= declarations(path.read_text(encoding="utf-8"))
    for name in ("retrieval", "generation"):
        code |= declarations((PACKAGE / "types" / f"{name}.py").read_text(encoding="utf-8"))

    assert code == adr_declarations()


def test_packages_export_the_adr_names() -> None:
    names = {name for name, tree in adr_declarations().items() if "'Protocol'" in tree}
    assert set(ports.__all__) == names
    assert {"GenerationOptions", "Message", "ScoredChunk", "Vector"} <= set(types.__all__)
