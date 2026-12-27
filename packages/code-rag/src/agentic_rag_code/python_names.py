"""Finds what a name means in Python files."""

import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TypeAlias

from agentic_rag_code.names import MAX_CHAIN, MODULE, Ref
from agentic_rag_code.types import FileSymbols, ImportedName, ParsedSymbol, SymbolKind

# A module is the path of its file or folder without the extension: "src/pkg" and "src/pkg/a".
_Target: TypeAlias = Ref | str

# Libraries have their own, such as `hybrid_property`.
_PROPERTY = re.compile(r"\w*property|setter|getter|deleter")
_CLASS_METHODS = {"__new__", "__init_subclass__", "__class_getitem__"}


@dataclass
class _Scope:
    symbol: ParsedSymbol
    children: dict[str, ParsedSymbol] = field(default_factory=dict)
    # Definitions under `if TYPE_CHECKING:`, used only when nothing else can have the name.
    declared: dict[str, ParsedSymbol] = field(default_factory=dict)
    imports: dict[str, list[ImportedName]] = field(default_factory=lambda: defaultdict(list))
    stars: list[ImportedName] = field(default_factory=list)
    bound: set[str] = field(default_factory=set)


class PythonResolver:
    """Finds what a name means, with the scope rules of Python."""

    def __init__(self, files: list[FileSymbols]) -> None:
        """Take every Python file of the repository."""
        paths = {file.path for file in files}
        self._folders = {str(parent) for path in paths for parent in PurePosixPath(path).parents}
        self._folders = {"" if folder == "." else folder for folder in self._folders}
        self._modules: dict[str, str] = {}
        # A package wins over a module with the same name.
        for path in sorted(paths, key=_is_package):
            self._modules[_module_of(path)] = path
        self._roots = {path: self._root(path) for path in paths}
        # Folders that are usually on the import path. Others count only for their packages.
        self._import_roots = {
            folder for folder in self._folders if folder.split("/")[-1] in ("", "src")
        }
        self._all_roots = self._import_roots | set(self._roots.values())
        self._scopes = {
            Ref(file.path, name): scope for file in files for name, scope in _scopes(file).items()
        }
        self._mros: dict[Ref, list[Ref]] = {}
        self._active: set[tuple[Ref, str]] = set()

    def symbol(self, path: str, scope: str, name: str, line: int) -> Ref | None:
        """Return the function, method or class that a dotted name means in a scope."""
        first, *rest = name.split(".")
        target: _Target | None
        if first == "super()" and rest:
            owner = self._method_around(Ref(path, scope))
            target = self._inherited(owner, rest.pop(0)) if owner else None
        else:
            target = self._name(Ref(path, scope), first, line)
        for part in rest:
            target = self._member(target, part) if target is not None else None
        return target if isinstance(target, Ref) and not target.instance else None

    def base(self, class_: Ref, written: str) -> Ref | None:
        """Return the class that a base of this class means."""
        symbol = self._scopes[class_].symbol
        name = written.split("[")[0].strip()
        target = self.symbol(class_.path, symbol.parent or MODULE, name, symbol.line_start)
        if target is None or target == class_ or not self._is_class(target):
            return None
        return target

    def imported(self, path: str, item: ImportedName) -> Ref | None:
        """Return the symbol an import names, or the module that has the name."""
        module = self._module(path, item.module)
        if module is None:
            return None
        target = self._member(module, item.name) if item.name else module
        if isinstance(target, Ref):
            return target
        file = self._modules.get(target or module) or self._modules.get(module)
        return Ref(file, MODULE) if file else None

    def _is_class(self, target: Ref) -> bool:
        return self._scopes[target].symbol.kind is SymbolKind.CLASS

    def _name(self, start: Ref, name: str, line: int) -> _Target | None:
        ref = start
        while True:
            scope = self._scopes[ref]
            # The names of a class are not visible inside its methods.
            if ref == start or scope.symbol.kind is not SymbolKind.CLASS:
                found, target = self._local(ref, name)
                if found:
                    # Here the last definition of the name has not run yet.
                    child = scope.children.get(name)
                    late = ref == start and child and child.line_end >= line
                    return None if late else target
            if scope.symbol.parent is None:
                return None
            ref = Ref(ref.path, scope.symbol.parent)

    def _local(self, ref: Ref, name: str) -> tuple[bool, _Target | None]:
        """Tell if a scope has a name, and what it is when only one thing can give it."""
        scope = self._scopes[ref]
        child = scope.children.get(name)
        imports = scope.imports.get(name, [])
        parameter = name in scope.symbol.parameters
        ways = [bool(child), bool(imports), name in scope.bound, parameter]
        if sum(ways) > 1 or name in scope.bound:
            return True, None
        if child:
            return True, Ref(ref.path, child.qualified_name)
        if parameter:
            return True, self._receiver(ref, name)
        # Two modules can import a name from each other.
        if (ref, name) in self._active:
            return False, None
        if len(self._active) >= MAX_CHAIN:
            return True, None
        self._active.add((ref, name))
        try:
            if imports:
                targets = {self._import(ref.path, item) for item in imports}
                return True, targets.pop() if len(targets) == 1 else None
            found, target = self._star(ref, name)
        finally:
            self._active.remove((ref, name))
        # What runs can come from a base class, or from an `import *` that is not known.
        is_class = scope.symbol.kind is SymbolKind.CLASS
        if not found and name in scope.declared and not is_class and not scope.stars:
            return True, Ref(ref.path, scope.declared[name].qualified_name)
        return found, target

    def _star(self, ref: Ref, name: str) -> tuple[bool, _Target | None]:
        targets = set()
        for item in self._scopes[ref].stars if not name.startswith("_") else ():
            file = self._modules.get(self._module(ref.path, item.module) or "")
            if file is None:  # the name can come from there
                return False, None
            found, target = self._local(Ref(file, MODULE), name)
            if found:
                targets.add(target)
        return bool(targets), targets.pop() if len(targets) == 1 else None

    def _receiver(self, ref: Ref, name: str) -> Ref | None:
        """Return the class of `self` or `cls`, None for every other parameter."""
        method = self._scopes[ref].symbol
        first = method.parameters[0] == name and method.kind is SymbolKind.METHOD
        if not first or method.parent is None or "staticmethod" in method.decorators:
            return None
        short = method.qualified_name.split(".")[-1]
        is_class = "classmethod" in method.decorators or short in _CLASS_METHODS
        return Ref(ref.path, method.parent, instance=not is_class)

    def _import(self, path: str, item: ImportedName) -> _Target | None:
        if item.name is None:
            # `import a.b` gives the name `a`, `import a.b as c` gives the module `a.b`.
            return self._module(path, item.module if item.alias else item.module.split(".")[0])
        module = self._module(path, item.module)
        return self._member(module, item.name) if module is not None else None

    def _member(self, target: _Target, name: str) -> _Target | None:
        """Return what `target.name` means."""
        if isinstance(target, Ref):
            class_ = Ref(target.path, target.name)
            return self._attribute(self._mro(class_), name) if self._is_class(class_) else None
        file = self._modules.get(target)
        if file:
            found, member = self._local(Ref(file, MODULE), name)
            if found:
                return member
        return _join(target, name)

    def _attribute(self, classes: list[Ref], name: str) -> _Target | None:
        method: ParsedSymbol | None = None
        target: _Target | None = None
        for class_ in classes:
            if class_ not in self._scopes:  # from another package: it can have the name
                return None
            scope = self._scopes[class_]
            found, runs = self._local(class_, name)
            if found:
                method, target = scope.children.get(name), runs
                break
            if method is None and (method := scope.declared.get(name)):
                target = Ref(class_.path, method.qualified_name)
        # Calling a property calls what it returns.
        kinds = [decorator.split(".")[-1] for decorator in method.decorators] if method else []
        return None if any(map(_PROPERTY.fullmatch, kinds)) else target

    def _inherited(self, method: Ref, name: str) -> _Target | None:
        parent = self._scopes[method].symbol.parent or MODULE
        return self._attribute(self._mro(Ref(method.path, parent))[1:], name)

    def _method_around(self, ref: Ref) -> Ref | None:
        while True:
            symbol = self._scopes[ref].symbol
            if symbol.kind is SymbolKind.METHOD:
                return ref
            if symbol.parent is None:
                return None
            ref = Ref(ref.path, symbol.parent)

    def _mro(self, class_: Ref) -> list[Ref]:
        """Return the order in which Python looks for an attribute.

        A base that is not in the repository is in the list, and has no scope.
        """
        if class_ in self._mros or class_ not in self._scopes:
            return self._mros.get(class_, [class_])
        unknown = Ref(class_.path, f"?{class_.name}")
        if len(self._active) >= MAX_CHAIN:
            return [class_, unknown]
        self._mros[class_] = [unknown]  # what a class that inherits from itself finds
        self._active.add((class_, ""))
        bases = [
            self.base(class_, base) or Ref(class_.path, f"?{base}")
            for base in self._scopes[class_].symbol.bases
            if base != "object"
        ]
        order = [class_]
        lists = [*map(self._mro, bases), bases]
        self._active.remove((class_, ""))
        while lists := [classes for classes in lists if classes]:
            heads = [classes[0] for classes in lists]
            tails = {class_ for classes in lists for class_ in classes[1:]}
            head = next((head for head in heads if head not in tails), None)
            if head is None:  # Python refuses such a class
                break
            order.append(head)
            lists = [[class_ for class_ in classes if class_ != head] for classes in lists]
        self._mros[class_] = order
        return order

    def _module(self, path: str, dotted: str) -> str | None:
        """Return the module that a name in an import statement means."""
        name = dotted.lstrip(".")
        relative = name.replace(".", "/")
        level = len(dotted) - len(name)
        if level:
            parents = [str(parent) for parent in PurePosixPath(path).parents]
            if level > len(parents):
                return None
            module = _join(parents[level - 1].removeprefix("."), relative)
            return module if module in self._modules or module in self._folders else None
        top = name.split(".")[0]
        if top in sys.stdlib_module_names:
            return None
        for known in (self._modules, self._folders):
            own = _join(self._roots[path], relative)
            if own in known:
                return own
            found = {
                module
                for root in self._all_roots
                if (module := _join(root, relative)) in known
                and (root in self._import_roots or self._is_package(_join(root, top)))
            }
            if found:
                return found.pop() if len(found) == 1 else None
        return None

    def _is_package(self, module: str) -> bool:
        return _is_package(self._modules.get(module, ""))

    def _root(self, path: str) -> str:
        """Return the folder that holds the outermost package of a file."""
        folder = _folder(path)
        while folder and self._is_package(folder):
            folder = _folder(folder)
        return folder


def _scopes(file: FileSymbols) -> dict[str, _Scope]:
    scopes = {symbol.qualified_name: _Scope(symbol) for symbol in file.symbols}
    for symbol in file.symbols:
        short = symbol.qualified_name.split(".")[-1].split("#")[0]
        if symbol.parent is not None:
            scope = scopes[symbol.parent]
            (scope.declared if symbol.type_only else scope.children)[short] = symbol
    for item in file.imports:
        if item.name == "*":
            scopes[item.scope].stars.append(item)
        else:
            name = item.alias or item.name or item.module.split(".")[0]
            scopes[item.scope].imports[name].append(item)
    for binding in file.bindings:
        scope = scopes[binding.scope]
        scope.bound.add(binding.name)
        first, _, attribute = binding.name.partition(".")
        # `self.run = ...` hides the method `run`.
        class_ = scope.symbol.parent if scope.symbol.kind is SymbolKind.METHOD else None
        if attribute and class_ and scope.symbol.parameters[:1] == (first,):
            scopes[class_].bound.add(attribute)
    return scopes


def _is_package(path: str) -> bool:
    return PurePosixPath(path).name == "__init__.py"


def _module_of(path: str) -> str:
    return _folder(path) if _is_package(path) else path.removesuffix(".py")


def _folder(path: str) -> str:
    return path.rpartition("/")[0]


def _join(folder: str, name: str) -> str:
    return "/".join(part for part in (folder, name) if part)
