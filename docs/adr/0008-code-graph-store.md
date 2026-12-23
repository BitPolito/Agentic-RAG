# 0008. Code graph model and CodeGraphStore port

- Status: Accepted
- Date: 2026-12-23

## Context

`CodeRetriever` (spec §6) finds symbols by meaning and by words, then adds their callers, callees and definitions. That needs a graph of the code. The spike in #16 tried to keep the graph in `ParentStore`, and it does not fit:

- `get_many` reads by id, so finding who calls a function means storing the callers in the function's own record.
- That record belongs to the file of the function. When the file of a caller is deleted, the record still lists the caller, and correcting it means rewriting other files.

This ADR fixes the data model, the ids and the port. The builder and the first adapter are #38, the Python extractor is #36. All of it lives in `agentic_rag_code`: the engine does not know about code.

## Decision

### 1. Nodes: module, class, function, method, type

There is one `module` node for each file. It stands for the file and for the code outside any class or function. Backlog and spec list `File` and `Module` separately, but in Python and in TypeScript a file is exactly one module, so the second node would add an edge and a step of depth to every search and no information.

A node has an id, a kind, a path, a qualified name and a line range. Its text stays in `ParentStore`, under the same id. Lines are 1-based and inclusive, are counted by `\n`, and include the decorators.

A lambda is not a node. What it calls belongs to the symbol around it.

TypeScript (#37) adds one kind and maps the rest to the ones above:

| In TypeScript | Kind |
|---|---|
| Interface, type alias | `type` |
| Enum, namespace | `class`: a named group of members, reached with a dot, that exists when the code runs |
| Function, or a variable that holds an arrow function or a function expression | `function` |
| Method, constructor, getter, setter, or a class field that holds a function | `method` |

A `type` disappears when the code is compiled, so a call never means it. This is why it is not a `class`. Interfaces and type aliases share one kind, because nothing in the graph treats them differently and the signature tells them apart. The members of an interface are not nodes. Neither are functions inside an object, functions passed to another function, such as `useCallback(() => ...)`, and the methods of a class without a name: they are like lambdas.

In TypeScript the lines of a symbol include the JSDoc comment above it, as they include the docstring in Python.

### 2. Edges

| Type | From | To |
|---|---|---|
| `defines` | module, class or function | a symbol directly inside it |
| `calls` | the symbol whose body has the call | the function, method or class called |
| `imports` | the symbol whose body has the import, usually the module | the module or symbol imported |
| `inherits` | class or type | each base class, and in TypeScript each interface it extends or implements |
| `references` | the symbol whose body has the name | a symbol that is named and not called, such as a decorator without arguments |

Python evaluates decorators, default values, annotations and base classes outside the body, so calls in them belong to the enclosing symbol. Imports under `if TYPE_CHECKING` count like the others, because annotations need them.

At first `references` edges come only from decorators, the only references #36 extracts.

In TypeScript a default value belongs to the function, because it is evaluated on each call. A JSX element such as `<Card />` is a call of the component. `<div>` is not, because it names a tag of the page.

### 3. Ids: `<repo>:<path>::<qualified.name>`

- `<repo>` is a slug with the same pattern as a namespace.
- `<path>` is relative to the root of the repository, with `/` as separator. It is also the `doc_id` of the file in the other stores.
- The qualified name is Python's `__qualname__`, in the normal form NFKC that Python uses to compare names.

| Case | Qualified name |
|---|---|
| Method, nested class | `Client.send`, `Outer.Inner` |
| Function or class inside a function | `outer.<locals>.inner` |
| Code outside classes and functions | `<module>` |
| Same name defined more than once in a scope | the last one is `f`, the earlier ones are `f#1`, `f#2` in source order |
| Member of a repeated class | `C#1.method` |

Repeated names are common: overloads, property getters and setters, and definitions in both branches of an `if`. In SQLAlchemy, 829 of the 12,862 symbols share their name with another one in the same scope. The last definition gets the plain name because it is the one that remains after the module runs, and for overloads it is the implementation. A call can then be resolved from the name alone.

In TypeScript, a type or a namespace can share the name of a function or a class, for example `function Card` and `interface Card`. The plain name goes to the last function, class or enum, because that is what a call means. A default export without a name is called `default`.

Two costs follow. The getter of a property that also has a setter is `C.x#1`. And adding a second definition gives the plain name to the new one, which only matters to those who saved an id, such as a benchmark with gold symbols.

A definition under `if TYPE_CHECKING:` keeps its node and its id, but it does not run. A call leads to it only when nothing else in the repository can have the name (#127).

Ids are never taken apart. The path and the name are fields of the node.

The alternative is to add the line number to every id. It is always unique, but any edit above a symbol would change its id and break the edges that arrive from other files.

### 4. Unresolved targets are kept, with a flag

In the six packages parsed for #16, between 53% and 86% of the calls have no target that simple rules can find: builtins, other packages, and methods of an object of unknown type. Such an edge is stored with `unresolved=True` and the name as written, for example `requests.get`, as its target. `neighbors` never follows it.

When the rules are not sure, the edge stays unresolved. A wrong edge would put unrelated code in front of the model, and a missing one leaves the two searches as they are.

### 5. Writes replace one file

The port has `replace`, `delete` and `drop`, like the stores of ADR-0005, and `<path>` takes the place of `doc_id`. Backlog item #35 lists `add_nodes`, `add_edges` and `delete_file`. They are rejected for the reason ADR-0005 gives for `add`: when a new version of a file has fewer symbols, the old ones stay.

An edge belongs to the file of its source. Deleting a file removes its nodes and the edges that leave them. Edges that arrive from other files stay stored and lead nowhere, so `neighbors` skips them. They work again when a symbol with that id returns, and the order in which files are written does not matter.

This has a limit. If a file changes what a name means, for example an `__init__.py` that now re-exports the function from another module, unchanged callers keep the old target until their edges are built again. #38 therefore resolves the whole repository on each run. Parsing and resolving 229,000 lines took 2 seconds in the spike, and 753,000 lines took 17.

### 6. Namespaces

The namespace is the first argument of every method, and it holds one repository at one commit. `<repo>` does not have to be equal to it: a benchmark can index `django-3f2a` and `django-9c1b` as two namespaces and still write the same symbol as `django:...` in both.

### 7. Sync, threads and errors

The port is synchronous and can be called from several threads, as in ADR-0005. It uses the errors of `agentic_rag.errors`:

- `IndexNotFound` when `neighbors` or `edges` reads a namespace never written, or dropped;
- `BackendUnavailable` when the store cannot be reached and a retry may work;
- `ValueError` for invalid arguments.

An unknown symbol or file is not an error: the result is empty.

### 8. First adapter: SQLite

The adapter uses `sqlite3` from the standard library, with one row per node and one per edge, and an index on each end of the edges. The candidates were measured on an Apple M2 Max, following `calls` and `defines` from 200 random symbols:

| | httpx, SQLite | httpx, networkx | sympy, SQLite | sympy, networkx |
|---|---|---|---|---|
| Lines of Python | 8,828 | 8,828 | 753,362 | 753,362 |
| Nodes / edges | 556 / 2,186 | same | 39,380 / 415,676 | same |
| `neighbors`, depth 2, p95 | 0.07 ms | 0.03 ms | 0.26 ms | 0.11 ms |
| `neighbors`, depth 3, p95 | 0.17 ms | 0.06 ms | 0.90 ms | 0.36 ms |
| Replace one file and save, median | 0.5 ms | 0.8 ms | 4 ms | 146 ms |
| Open | 0.2 ms | under 5 ms | 2 ms | 450 ms |
| Size on disk | under 1 MB | under 1 MB | 217 MB | 25 MB |

httpx is the suggested target of #40, and sympy stands for a large repository. networkx is faster to read, but both answer in less than a millisecond. It loses on writes: it has no storage of its own, so every change writes the whole graph again, and two processes cannot share it. It would also be a new dependency.

SQLite needs more disk because the long ids are repeated in every edge and in the indexes. Integer keys inside the adapter can fix that without changing the port.

## Signatures

Types go in `agentic_rag_code.types`, the protocol in `agentic_rag_code.ports`.

```python
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol, runtime_checkable

from agentic_rag.types import Namespace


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


@runtime_checkable
class CodeGraphStore(Protocol):
    """Symbols of a repository and the edges between them."""

    def replace(
        self, namespace: Namespace, path: str, symbols: Sequence[Symbol], edges: Sequence[Edge]
    ) -> None:
        """Make these the only symbols and outgoing edges of the file."""

    def neighbors(
        self,
        namespace: Namespace,
        symbol_id: str,
        edge_types: AbstractSet[EdgeType],
        depth: int = 1,
        *,
        direction: Literal["out", "in"] = "out",
    ) -> list[Symbol]:
        """Return the symbols within depth steps, nearest first and then by id."""

    def edges(self, namespace: Namespace, path: str) -> list[Edge]:
        """Return the edges that leave the symbols of one file, unresolved ones included."""

    def delete(self, namespace: Namespace, path: str) -> None:
        """Remove the symbols of one file and the edges that leave them."""

    def drop(self, namespace: Namespace) -> None:
        """Remove the namespace and everything in it."""
```

With `direction="in"`, `neighbors` follows the edges backwards: `{CALLS}` gives the callers. It returns whole symbols because evidence needs the path and the lines. `edges` lets #38 show that unresolved calls are kept, and #40 count them.

Rules for the conformance suite of #38, beyond the types:

- `replace`, `delete` and `drop` can be repeated with the same result. `delete` and `drop` of something absent do nothing.
- `replace` is one step: if it fails, the old version of the file is still there.
- `replace` raises `ValueError` if a symbol has another path, if two symbols have the same id, or if the source of an edge is not among the symbols. The target of an edge is not checked.
- `neighbors` raises `ValueError` if `depth` is below 1. It never returns the symbol it starts from, also when there is a cycle, and returns every other symbol once.

## Consequences

- `CodeRetriever` gets neighbours as symbols and their text from `ParentStore`, which needs one record for each symbol, not only for those with children.
- A search needs two calls to add both callers and callees.
- The graph is derived from the source. It can always be dropped and built again, so an adapter needs no migrations.
- #38 follows the names used here. The `neighbors("fixture:pkg/a.py::f", {"calls"}, 1)` of its acceptance criterion gains the namespace as first argument.
- The line range of a search result is not covered here. `Chunk` has no field for it, and #39 needs one: see the report in #16.
