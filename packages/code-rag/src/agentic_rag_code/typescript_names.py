"""Finds what a name means in TypeScript files."""

import posixpath
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TypeAlias

from agentic_rag_code.names import MAX_CHAIN, MODULE, Ref
from agentic_rag_code.types import FileSymbols, ImportedName, ParsedSymbol, SymbolKind

# A module is the path of its file.
_Target: TypeAlias = Ref | str

# In the order of the compiler, which takes a file before a folder.
_SUFFIXES = (".ts", ".tsx", ".d.ts", "/index.ts", "/index.tsx", "/index.d.ts")
_JAVASCRIPT = re.compile(r"\.jsx?$")
_NAMESPACE = re.compile(r"(namespace|module)\s+[^\s=]")


@dataclass
class _Scope:
    symbol: ParsedSymbol
    children: dict[str, ParsedSymbol] = field(default_factory=dict)
    imports: dict[str, list[ImportedName]] = field(default_factory=lambda: defaultdict(list))
    bound: set[str] = field(default_factory=set)


class TypeScriptResolver:
    """Finds what a name means, with the scope rules of TypeScript."""

    def __init__(self, files: list[FileSymbols]) -> None:
        """Take every TypeScript file of the repository."""
        self._files = {file.path: file for file in files}
        self._exports: dict[tuple[str, str], _Target | None] = {}
        self._scopes = {
            Ref(file.path, name): scope for file in files for name, scope in _scopes(file).items()
        }

    def symbol(self, path: str, scope: str, name: str, line: int) -> Ref | None:
        """Return the function, method or class that a dotted name means in a scope."""
        first, *rest = name.split(".")
        target = self._name(Ref(path, scope), first)
        for part in rest:
            target = self._member(target, part) if target is not None else None
        if isinstance(target, str):  # `import f = require("./f")` can give a function
            target = self._export(target, "export=")
        return target if isinstance(target, Ref) and not self._is_type(target) else None

    def base(self, class_: Ref, written: str) -> Ref | None:
        """Return the class or interface that a base of this class or interface means."""
        first, *rest = written.split("<")[0].strip().split(".")
        parent = self._scopes[class_].symbol.parent or MODULE
        target = self._name(Ref(class_.path, parent), first, types=True)
        for part in rest:
            target = self._member(target, part) if target is not None else None
        if not isinstance(target, Ref) or target == class_:
            return None
        kinds = (SymbolKind.CLASS, SymbolKind.TYPE)
        return target if self._scopes[target].symbol.kind in kinds else None

    def imported(self, path: str, item: ImportedName) -> Ref | None:
        """Return the symbol an import names, or the module that has the name."""
        module = self._module(path, item.module)
        if module is None:
            return None
        target = self._export(module, item.name) if item.name else None
        return target if isinstance(target, Ref) else Ref(target or module, MODULE)

    def _is_type(self, target: Ref) -> bool:
        return self._scopes[target].symbol.kind is SymbolKind.TYPE

    def _name(self, ref: Ref, name: str, *, types: bool = False) -> _Target | None:
        while True:
            scope = self._scopes[ref]
            is_class = scope.symbol.kind is SymbolKind.CLASS
            # The members of a class are reached only through `this` or its name.
            if not is_class or _NAMESPACE.match(scope.symbol.signature):
                found, target = self._local(ref, name, types=types)
                if found:
                    return target
            if scope.symbol.parent is None:
                return None
            ref = Ref(ref.path, scope.symbol.parent)

    def _local(
        self, ref: Ref, name: str, *, types: bool, depth: int = 0
    ) -> tuple[bool, _Target | None]:
        """Tell if a scope has a name, and what it is when only one thing can give it."""
        scope = self._scopes[ref]
        child = scope.children.get(name)
        is_type = child is not None and child.kind is SymbolKind.TYPE
        if is_type and not types:
            child = None
        imports = scope.imports.get(name, [])
        # A type and a variable can share a name, as `const User = object()` and `type User`.
        hidden = name in scope.bound or name in scope.symbol.parameters
        if (hidden and not (child and is_type)) or (child and imports):
            return True, None
        if child:
            return True, Ref(ref.path, child.qualified_name)
        return bool(imports), self._only(self._import(ref.path, item, depth) for item in imports)

    def _import(self, path: str, item: ImportedName, depth: int) -> _Target | None:
        module = self._module(path, item.module)
        if module is None or item.name is None:
            return module
        return self._export(module, item.name, depth)

    def _export(self, path: str, name: str, depth: int = 0) -> _Target | None:
        """Return what a module exports with a name, directly or from other modules."""
        if depth == 0:
            # Kept for one search only: near the end of a chain, the answer depends on its start.
            self._exports.clear()
        key = (path, name)
        if key not in self._exports and depth < MAX_CHAIN:
            self._exports[key] = self._find_export(path, name, depth + 1)
        return self._exports.get(key)

    def _find_export(self, path: str, name: str, depth: int) -> _Target | None:
        file = self._files[path]
        names = {item.local for item in file.exports if item.name == name}
        if names:
            module = Ref(path, MODULE)
            return self._only(self._local(module, n, types=True, depth=depth)[1] for n in names)
        passed = [item for item in file.imports if item.exported]
        if named := [item for item in passed if (item.alias or item.name) == name]:
            return self._only(self._import(path, item, depth) for item in named)
        if name == "default":  # `import a from` a module with `export =`
            return self._export(path, "export=", depth)
        modules = {self._module(path, item.module) for item in passed if item.name == "*"}
        return self._only({self._export(m, name, depth) for m in modules if m} - {None})

    def _only(self, targets: Iterable[_Target | None]) -> _Target | None:
        found = set(targets)
        return found.pop() if len(found) == 1 else None

    def _member(self, target: _Target, name: str) -> _Target | None:
        """Return what `target.name` means."""
        if isinstance(target, str):
            return self._export(target, name)
        scope = self._scopes[target]
        if not _NAMESPACE.match(scope.symbol.signature):
            return None
        return self._local(target, name, types=True)[1]

    def _module(self, path: str, written: str) -> str | None:
        """Return the file that the name of a module means."""
        if not written.startswith("."):
            return None
        return self._file(posixpath.normpath(posixpath.join(posixpath.dirname(path), written)))

    def _file(self, module: str) -> str | None:
        # The compiler reads "./a.js" as "./a.ts".
        for stem in (module, _JAVASCRIPT.sub("", module)):
            for suffix in ("", *_SUFFIXES):
                file = posixpath.normpath(stem + suffix)
                if file in self._files:
                    return file
        return None


def _scopes(file: FileSymbols) -> dict[str, _Scope]:
    scopes = {symbol.qualified_name: _Scope(symbol) for symbol in file.symbols}
    for symbol in file.symbols:
        if symbol.parent is not None:
            prefix = "" if symbol.parent == MODULE else f"{symbol.parent}."
            short = symbol.qualified_name.removeprefix(prefix).removeprefix("<locals>.")
            scopes[symbol.parent].children[short] = symbol
    for item in file.imports:
        if (name := item.alias or item.name) and not item.exported:
            scopes[item.scope].imports[name].append(item)
    for binding in file.bindings:
        scopes[binding.scope].bound.add(binding.name)
    return scopes
