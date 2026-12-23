"""Finds what a name means in TypeScript files."""

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TypeAlias

from agentic_rag_code.names import MAX_CHAIN, MODULE, Ref
from agentic_rag_code.types import FileSymbols, ImportedName, ParsedSymbol, SymbolKind
from agentic_rag_code.typescript_modules import ModuleFinder

# A module is the path of its file.
_Target: TypeAlias = Ref | str

_NAMESPACE = re.compile(r"(namespace|module)\s+[^\s=]")
_MODIFIERS = re.compile(r"([a-z]+\s+)*")


@dataclass
class _Scope:
    symbol: ParsedSymbol
    children: dict[str, ParsedSymbol] = field(default_factory=dict)
    imports: dict[str, list[ImportedName]] = field(default_factory=lambda: defaultdict(list))
    bound: set[str] = field(default_factory=set)
    # Of a class: static ones apart, and None for a getter or setter, whose value is unknown.
    members: dict[tuple[bool, str], ParsedSymbol | None] = field(default_factory=dict)


class TypeScriptResolver:
    """Finds what a name means, with the scope rules of TypeScript."""

    def __init__(self, files: list[FileSymbols], settings: Mapping[str, str]) -> None:
        """Take every TypeScript file of the repository, and its settings by path."""
        self._files = {file.path: file for file in files}
        self._modules = ModuleFinder(self._files, settings)
        self._exports: dict[tuple[str, str], _Target | None] = {}
        self._scopes = {
            Ref(file.path, name): scope for file in files for name, scope in _scopes(file).items()
        }

    def symbol(self, path: str, scope: str, name: str, line: int) -> Ref | None:
        """Return the function, method or class that a dotted name means in a scope."""
        first, *rest = name.split(".")
        if first in ("this", "super"):
            return self._inherited(Ref(path, scope), first, rest)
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
        module = self._modules.find(path, item.module)
        if module is None:
            return None
        target = self._export(module, item.name) if item.name else None
        return target if isinstance(target, Ref) else Ref(target or module, MODULE)

    def _inherited(self, ref: Ref, first: str, rest: list[str]) -> Ref | None:
        """Return what `this.name`, `super.name` or `super` means in a scope."""
        scope = self._scopes[ref]
        while scope.symbol.kind is SymbolKind.FUNCTION and scope.symbol.parent:
            # Only an arrow function keeps the `this` of the scope around it.
            if "this" in scope.bound or re.search(r"\bfunction\b", scope.symbol.signature):
                return None
            ref = Ref(ref.path, scope.symbol.parent)
            scope = self._scopes[ref]
        if scope.symbol.kind is not SymbolKind.METHOD or "this" in scope.bound:
            return None
        class_: Ref | None = Ref(ref.path, scope.symbol.parent or MODULE)
        if class_ and first == "super":
            class_ = self._superclass(class_)
        if not rest and first == "super":
            return class_
        if class_ is None or len(rest) != 1:
            return None
        return self._class_member(class_, rest[0], static=_modifiers(scope.symbol)[0])

    def _class_member(self, class_: Ref | None, name: str, *, static: bool) -> Ref | None:
        """Return the method, or the class in a static field, that a class has or inherits."""
        for _ in range(MAX_CHAIN):  # classes can extend each other
            if class_ is None or name in self._scopes[class_].bound:
                return None
            members = self._scopes[class_].members
            if (static, name) in members:
                found = members[static, name]
                return Ref(class_.path, found.qualified_name) if found else None
            class_ = self._superclass(class_)
        return None

    def _superclass(self, class_: Ref) -> Ref | None:
        symbol = self._scopes[class_].symbol
        # `bases` has the interfaces too, after the class.
        if not symbol.bases or not re.search(r"\bextends\b", symbol.signature):
            return None
        return self.base(class_, symbol.bases[0])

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
        module = self._modules.find(path, item.module)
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
        modules = {self._modules.find(path, item.module) for item in passed if item.name == "*"}
        return self._only({self._export(m, name, depth) for m in modules if m} - {None})

    def _only(self, targets: Iterable[_Target | None]) -> _Target | None:
        found = set(targets)
        return found.pop() if len(found) == 1 else None

    def _member(self, target: _Target, name: str) -> _Target | None:
        """Return what `target.name` means."""
        if isinstance(target, str):
            return self._export(target, name)
        symbol = self._scopes[target].symbol
        if symbol.kind is not SymbolKind.CLASS:
            return None
        if not _NAMESPACE.match(symbol.signature):
            return self._class_member(target, name, static=True)
        return self._local(target, name, types=True)[1]


def _scopes(file: FileSymbols) -> dict[str, _Scope]:
    scopes = {symbol.qualified_name: _Scope(symbol) for symbol in file.symbols}
    for symbol in file.symbols:
        if symbol.parent is not None:
            prefix = "" if symbol.parent == MODULE else f"{symbol.parent}."
            short = symbol.qualified_name.removeprefix(prefix).removeprefix("<locals>.")
            scopes[symbol.parent].children[short] = symbol
            static, has_value = _modifiers(symbol)
            # Without the number of a repeated name. The last one has the body.
            short = re.sub(r"(?<=.)#\d+$", "", short)
            scopes[symbol.parent].members[static, short] = None if has_value else symbol
    for item in file.imports:
        if (name := item.alias or item.name) and not item.exported:
            scopes[item.scope].imports[name].append(item)
    for binding in file.bindings:
        scope = scopes[binding.scope]
        scope.bound.add(binding.name)
        if binding.name.startswith("this."):  # the name belongs to the class
            while scope.symbol.kind is not SymbolKind.CLASS and scope.symbol.parent:
                scope = scopes[scope.symbol.parent]
            if scope.symbol.kind is SymbolKind.CLASS:
                scope.bound.add(binding.name.removeprefix("this."))
    return scopes


def _modifiers(member: ParsedSymbol) -> tuple[bool, bool]:
    """Tell if a member is static, and if it is a getter or a setter."""
    match = _MODIFIERS.match(member.signature)
    words = match[0].split() if match else []
    return "static" in words, "get" in words or "set" in words
