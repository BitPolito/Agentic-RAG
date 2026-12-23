"""Data model of the source code of a repository."""

from dataclasses import dataclass
from enum import StrEnum


class SymbolKind(StrEnum):
    """What a symbol is."""

    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    TYPE = "type"


class EdgeType(StrEnum):
    """How one symbol depends on another."""

    DEFINES = "defines"
    CALLS = "calls"
    IMPORTS = "imports"
    INHERITS = "inherits"
    REFERENCES = "references"


@dataclass(frozen=True)
class Symbol:
    """A node of the graph. Lines are 1-based and inclusive."""

    id: str
    kind: SymbolKind
    path: str
    qualified_name: str
    line_start: int
    line_end: int


@dataclass(frozen=True)
class Edge:
    """A dependency. The target is a symbol id, or the name as written if it is unresolved."""

    source: str
    type: EdgeType
    target: str
    line: int
    unresolved: bool = False


def symbol_id(repo: str, path: str, qualified_name: str) -> str:
    """Return the id of a symbol in every store (ADR-0008). Ids are never taken apart."""
    return f"{repo}:{path}::{qualified_name}"


@dataclass(frozen=True)
class ParsedSymbol:
    """A module, class, function, method or type, as its file defines it.

    Attributes:
        qualified_name: Unique in the file, such as "Client.send". ADR-0008 has the rules.
        parent: Qualified name of the symbol that directly contains this one. None for the module.
        signature: Source from `async`, `def` or `class` to the colon, without it. In TypeScript
            it ends before the body. Empty for the module.
        docstring: Without the indentation, as `inspect.getdoc` returns it. In TypeScript the
            JSDoc comment.
        line_start: 1-based. The first decorator or the JSDoc comment, if there is one.
        line_end: 1-based and inclusive.
        decorators: Source of each decorator, without the @.
        bases: Source of each base class, without keywords such as `metaclass`. In TypeScript
            also the interfaces after `implements`.
        parameters: Names of the parameters in order, without stars. A pattern gives the names
            inside it.
        type_only: True under `if TYPE_CHECKING:`, where it exists only for the type checker.
    """

    kind: SymbolKind
    qualified_name: str
    parent: str | None
    signature: str
    docstring: str | None
    line_start: int
    line_end: int
    decorators: tuple[str, ...] = ()
    bases: tuple[str, ...] = ()
    parameters: tuple[str, ...] = ()
    type_only: bool = False


@dataclass(frozen=True)
class ImportedName:
    """One name brought in by an import statement.

    In TypeScript also one name that `export ... from` passes on.

    Attributes:
        scope: Qualified name of the symbol whose body has the statement.
        module: As written, so a relative import keeps its dots: "..pkg.mod".
        name: What `from module import name` takes, "*" for everything. None for `import module`.
            In TypeScript "default" for the default export, and None for the whole module, with
            no alias when nothing gets a name, as in `import "./setup"`.
        alias: The name after `as`.
        exported: True for `export ... from`, which gives no name to the file itself.
    """

    scope: str
    module: str
    name: str | None
    alias: str | None
    line: int
    exported: bool = False


@dataclass(frozen=True)
class CallSite:
    """One call. A call of something without a name, as `(a or b)()`, is not recorded.

    Attributes:
        scope: Qualified name of the symbol whose body has the call.
        callee: Dotted name, without arguments: "client.get", "super().close", "handlers[].run".
            It starts with a dot when the object has no name, as ".join" for `", ".join(names)`.
        line: Where the name of the callee ends.
    """

    scope: str
    callee: str
    line: int


@dataclass(frozen=True)
class Binding:
    """A name given a value by something else than a definition, an import or a parameter.

    In TypeScript also a name that definitions in different blocks of the same scope share.

    Attributes:
        scope: Qualified name of the symbol the name belongs to.
        name: As in "x = 1" or "for x in y". Dotted for an attribute, as "self.run". In
            TypeScript "this" when a function or class without a name gives it another meaning.
    """

    scope: str
    name: str


@dataclass(frozen=True)
class ExportedName:
    """One name that a TypeScript file exports from its own code.

    Attributes:
        name: What other files import, "default" for the default export, "export=" for the
            object that `export =` exports.
        local: Its name in this file. For a default export without a name it is "default", which
            is also the qualified name of the symbol.
    """

    name: str
    local: str


@dataclass(frozen=True)
class FileSymbols:
    """What one source file defines, imports and calls.

    Attributes:
        symbols: The module first, then each symbol before the ones it contains.
        has_errors: True when a part of the file could not be parsed. Symbols can be missing.
        bindings: Names that can hide a definition or an import. Variables of a comprehension
            or a lambda count for the symbol around it, and so does every name in a `case`.
        exports: Empty for Python, which exports every name.
    """

    path: str
    symbols: tuple[ParsedSymbol, ...]
    imports: tuple[ImportedName, ...]
    calls: tuple[CallSite, ...]
    has_errors: bool
    bindings: tuple[Binding, ...] = ()
    exports: tuple[ExportedName, ...] = ()
