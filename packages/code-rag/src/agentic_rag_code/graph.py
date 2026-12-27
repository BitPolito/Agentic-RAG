"""Builds the graph of a repository from what its files define, import and call.

Only the source is read, so an edge is resolved when the rules leave one possible target. ADR-0008
prefers a missing edge to a wrong one.
"""

import re
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import TypeAlias

from agentic_rag.types import Namespace
from pydantic import TypeAdapter

from agentic_rag_code.names import Ref
from agentic_rag_code.python_names import PythonResolver
from agentic_rag_code.types import Edge, EdgeType, FileSymbols, Symbol, symbol_id
from agentic_rag_code.typescript_names import TypeScriptResolver

FileGraph: TypeAlias = tuple[list[Symbol], list[Edge]]

_DOTTED = re.compile(r"\w+(\.\w+)*")


def build_graph(
    repo: Namespace,
    files: Iterable[FileSymbols],
    settings: Mapping[str, str] = MappingProxyType({}),
) -> dict[str, FileGraph]:
    """Resolve the names of a whole repository.

    Names never lead from Python to TypeScript, or back.

    Args:
        repo: First part of the symbol ids.
        files: Every file of the repository, each path once.
        settings: The text of each `tsconfig*.json` and `package.json`, by path. Without them,
            TypeScript files find only the modules with a relative name. A file that is not valid
            is ignored.

    Returns:
        The symbols and edges of each path, ready for `CodeGraphStore.replace`.

    Raises:
        ValueError: If repo is not a slug.
    """
    TypeAdapter(Namespace).validate_python(repo)
    files = list(files)
    python = PythonResolver([file for file in files if _is_python(file)])
    typescript = TypeScriptResolver([file for file in files if not _is_python(file)], settings)
    return {
        file.path: _build_file(repo, file, python if _is_python(file) else typescript)
        for file in files
    }


def _build_file(
    repo: str, file: FileSymbols, resolver: PythonResolver | TypeScriptResolver
) -> FileGraph:
    def edge(scope: str, type_: EdgeType, target: Ref | None, written: str, line: int) -> Edge:
        name = symbol_id(repo, target.path, target.name) if target else written
        source = symbol_id(repo, file.path, scope)
        return Edge(source, type_, name, line, unresolved=target is None)

    symbols: list[Symbol] = []
    edges: list[Edge] = []
    for s in file.symbols:
        id_ = symbol_id(repo, file.path, s.qualified_name)
        symbols.append(Symbol(id_, s.kind, file.path, s.qualified_name, s.line_start, s.line_end))
        if s.parent is None:
            continue
        line = s.line_start
        this = Ref(file.path, s.qualified_name)
        edges.append(edge(s.parent, EdgeType.DEFINES, this, "", line))
        for base in s.bases:
            target = resolver.base(this, base)
            edges.append(edge(s.qualified_name, EdgeType.INHERITS, target, base, line))
        for decorator in s.decorators:
            if _DOTTED.fullmatch(decorator):
                target = resolver.symbol(file.path, s.parent, decorator, line)
                edges.append(edge(s.parent, EdgeType.REFERENCES, target, decorator, line))
    for item in file.imports:
        dot = "" if item.module.endswith(".") else "."
        written = f"{item.module}{dot}{item.name}" if item.name else item.module
        target = resolver.imported(file.path, item)
        edges.append(edge(item.scope, EdgeType.IMPORTS, target, written, item.line))
    for call in file.calls:
        target = resolver.symbol(file.path, call.scope, call.callee, call.line)
        edges.append(edge(call.scope, EdgeType.CALLS, target, call.callee, call.line))
    return symbols, edges


def _is_python(file: FileSymbols) -> bool:
    return file.path.endswith((".py", ".pyi"))
