"""Symbols, imports and calls of a Python file."""

import ast
import inspect
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator

import tree_sitter_python
from tree_sitter import Language, Node, Parser

from agentic_rag_code.types import (
    Binding,
    CallSite,
    FileSymbols,
    ImportedName,
    ParsedSymbol,
    SymbolKind,
)

_DEFINITIONS = ("function_definition", "class_definition")
_IMPORTS = ("import_statement", "import_from_statement", "future_import_statement")
# Nodes that give a name a value, with the field that has the name.
_TARGETS = {
    "assignment": "left",
    "augmented_assignment": "left",
    "named_expression": "name",
    "for_statement": "left",
    "for_in_clause": "left",
    "type_alias_statement": "left",
    "lambda": "parameters",
}

# Without a limit a chain of n calls has n names of up to n parts. The graph does not follow a call
# inside a name, so the start of a longer one is of no use.
_LONGEST_NAME = 100


def extract(path: str, source: str) -> FileSymbols:
    r"""Read the symbols of a file, without running it.

    A syntax error does not stop the extraction: the code around it is still read, and
    `has_errors` is set.

    Args:
        path: Path relative to the root of the repository, with `/`. Only copied to the result.
        source: Text of the file. Only `\n` ends a line, so read the file with universal
            newlines.
    """
    root = _parse(source)
    line_count = source.count("\n") + (not source.endswith("\n"))
    module = ParsedSymbol(SymbolKind.MODULE, "<module>", None, "", _docstring(root), 1, line_count)

    symbols: list[ParsedSymbol] = []
    imports: list[ImportedName] = []
    calls: list[CallSite] = []
    bindings: list[Binding] = []
    # Stacks and not recursion, because generated code can nest thousands of expressions.
    scopes: list[tuple[ParsedSymbol, Node | None]] = [(module, root)]
    while scopes:
        symbol, body = scopes.pop()
        symbols.append(symbol)
        scope = symbol.qualified_name
        definitions: list[Node] = []
        nodes = [body] if body else []
        while nodes:
            node = nodes.pop()
            children = node.named_children
            if node.type in _DEFINITIONS:
                definitions.append(node)
                # Decorators, defaults, annotations and bases are evaluated in this scope.
                inner = node.child_by_field_name("body")
                children = [child for child in children if child != inner]
            elif node.type in _IMPORTS:
                imports += _imported_names(node, scope)
            elif node.type == "call":
                function = node.child_by_field_name("function")
                if function and (callee := _callee(function)):
                    calls.append(CallSite(scope, callee, function.end_point.row + 1))
            bindings += _bindings(node, symbol)
            nodes += reversed(children)
        scopes += reversed(list(_define(symbol, definitions)))
    return FileSymbols(
        path, tuple(symbols), tuple(imports), tuple(calls), root.has_error, tuple(bindings)
    )


def _define(
    parent: ParsedSymbol, definitions: list[Node]
) -> Iterator[tuple[ParsedSymbol, Node | None]]:
    """Turn the definitions of one scope into symbols, each with its body."""
    in_class = parent.kind is SymbolKind.CLASS
    if parent.kind is SymbolKind.MODULE:
        prefix = ""
    else:
        prefix = f"{parent.qualified_name}." + ("" if in_class else "<locals>.")
    total = Counter(map(_name, definitions))
    seen: Counter[str] = Counter()
    for node in definitions:
        name = _name(node)
        seen[name] += 1
        # The last definition is what the name means once the scope has run.
        number = f"#{seen[name]}" if seen[name] < total[name] else ""
        if node.type == "class_definition":
            kind = SymbolKind.CLASS
        else:
            kind = SymbolKind.METHOD if in_class else SymbolKind.FUNCTION

        body = node.child_by_field_name("body")
        colon = next((child for child in node.children if child.type == ":"), None)
        header = (node.text or b"")[: colon.start_byte - node.start_byte if colon else None]
        parameters = node.child_by_field_name("parameters")
        superclasses = node.child_by_field_name("superclasses")
        bases = superclasses.named_children if superclasses else []
        whole = node.parent if node.parent and node.parent.type == "decorated_definition" else node
        symbol = ParsedSymbol(
            kind=kind,
            qualified_name=f"{prefix}{name}{number}",
            parent=parent.qualified_name,
            signature=header.decode().strip(),
            docstring=_docstring(body) if body else None,
            line_start=whole.start_point.row + 1,
            line_end=whole.end_point.row + 1,
            decorators=tuple(
                _text(child).removeprefix("@").strip()
                for child in whole.named_children
                if child.type == "decorator"
            ),
            bases=tuple(
                _text(base) for base in bases if base.type not in ("keyword_argument", "comment")
            ),
            parameters=tuple(_targets(parameters)) if parameters else (),
            type_only=_is_type_only(node),
        )
        yield symbol, body


def _is_type_only(definition: Node) -> bool:
    """Tell if a definition is under `if TYPE_CHECKING:` in its own scope."""
    node = definition
    while (parent := node.parent) and parent.type not in _DEFINITIONS:
        condition = parent.child_by_field_name("condition")
        if condition and parent.child_by_field_name("consequence") == node:
            name = condition.child_by_field_name("attribute") or condition
            if _text(name) == "TYPE_CHECKING":
                return True
        node = parent
    return False


def _bindings(node: Node, scope: ParsedSymbol) -> Iterator[Binding]:
    target: Node | None = node
    owners = [scope.qualified_name]
    if node.type in _TARGETS:
        target = node.child_by_field_name(_TARGETS[node.type])
    elif node.type == "global_statement":
        owners.append("<module>")
    elif node.type == "nonlocal_statement" and scope.parent:
        owners.append(scope.parent)
    elif node.type not in ("as_pattern_target", "case_pattern"):
        return
    for name in _targets(target) if target else ():
        yield from (Binding(owner, name) for owner in owners)


def _targets(node: Node) -> Iterator[str]:
    """Return the names in a list of parameters or on the left of an assignment."""
    nodes = [node]
    while nodes:
        node = nodes.pop()
        if node.type == "identifier":
            yield _identifier(node)
        elif node.type == "attribute":
            yield _callee(node)
        elif node.type != "subscript":
            hidden = [node.child_by_field_name(field) for field in ("type", "value")]
            nodes += [child for child in reversed(node.named_children) if child not in hidden]


def _imported_names(statement: Node, scope: str) -> Iterator[ImportedName]:
    line = statement.start_point.row + 1
    source = statement.child_by_field_name("module_name")
    module = _dotted(source) if source else "__future__"
    if any(child.type == "wildcard_import" for child in statement.named_children):
        yield ImportedName(scope, module, "*", None, line)
    for child in statement.children_by_field_name("name"):
        name = _dotted(child.child_by_field_name("name") or child)
        if statement.type == "import_statement":
            yield ImportedName(scope, name, None, _name(child, "alias") or None, line)
        else:
            yield ImportedName(scope, module, name, _name(child, "alias") or None, line)


def _callee(function: Node) -> str:
    """Return the dotted name of what is called, empty if no part of it has a name.

    A name over the limit keeps only its end, as if what comes before had no name.
    """
    parts: list[str] = []
    node: Node | None = function
    while node and len(parts) < _LONGEST_NAME:
        if node.type == "identifier":
            parts.append(_identifier(node))
            break
        if node.type == "attribute":
            parts.append(f".{_name(node, 'attribute')}")
            node = node.child_by_field_name("object")
        elif node.type == "call":
            parts.append("()")
            node = node.child_by_field_name("function")
        elif node.type == "subscript":
            parts.append("[]")
            node = node.child_by_field_name("value")
        elif node.type in ("parenthesized_expression", "list_splat"):  # (a.b)() and [*a.b()]
            node = next((child for child in node.named_children if child.type != "comment"), None)
        else:
            break
    callee = "".join(reversed(parts))
    return callee if callee.strip("()[]") else ""


def _docstring(body: Node) -> str | None:
    statement = next((child for child in body.named_children if child.type != "comment"), None)
    if statement is None or statement.type != "expression_statement":
        return None
    value = statement.named_children[0] if statement.named_children else None
    if value is None or value.type not in ("string", "concatenated_string"):
        return None
    try:
        text = ast.literal_eval(_text(value))
    except (ValueError, SyntaxError):  # an f-string, or damaged by a syntax error
        return None
    return inspect.cleandoc(text) if isinstance(text, str) else None


def _name(node: Node, field: str = "name") -> str:
    name = node.child_by_field_name(field)
    return _identifier(name) if name else ""


def _dotted(node: Node) -> str:
    # The dots of a name can have spaces and line continuations around them.
    return "".join(unicodedata.normalize("NFKC", _text(node)).replace("\\\n", "").split())


def _identifier(node: Node) -> str:
    # Python compares names in this form.
    return unicodedata.normalize("NFKC", _text(node))


def _text(node: Node) -> str:
    return (node.text or b"").decode()


def statement_lines(source: str) -> dict[int, int]:
    """Return the lines where a file can be cut without cutting a statement, with their depth.

    A block can be cut between its statements, so `if`, `for`, `def` and the like only stay whole
    up to their colon. A low depth is a better place: it grows with the nesting, and is higher
    before a clause such as `else`, and between a comment and what follows it.
    """
    lines = source.split("\n")
    root = _parse(source)
    cuts: dict[int, int] = {}
    inside: set[int] = set()

    def add(line: int, depth: int, *, clause: bool = False) -> None:
        # `lstrip` would copy a long line for each statement after it.
        after_comment = re.match(r"\s*#", lines[line - 2]) is not None
        depth = 2 * depth + (clause or after_comment)
        cuts[line] = min(cuts.get(line, depth), depth)

    # A statement or a clause such as `else`, its depth, and the line where its header starts.
    nodes = [(child, 0, child.start_point.row + 1) for child in root.named_children]
    for _, depth, line in nodes:
        add(line, depth)
    while nodes:
        node, depth, first = nodes.pop()
        header_end: int | None = first
        for child in node.children:
            line = child.start_point.row + 1
            if child.type == "block":
                if header_end:
                    inside.update(range(first + 1, header_end + 1))
                    header_end = None
                for statement in child.named_children:
                    line = statement.start_point.row + 1
                    add(line, depth + 1)
                    nodes.append((statement, depth + 1, line))
            elif any(part.type == "block" for part in child.children):
                if header_end is None:  # else, except and so on
                    add(line, depth, clause=True)
                    first = line
                # Otherwise a definition, whose header starts at its decorators.
                nodes.append((child, depth, first))
                header_end = None
            elif child.type == "comment":
                add(line, depth + 1)
            elif header_end:
                header_end = child.end_point.row + 1
        if header_end:
            inside.update(range(first + 1, node.end_point.row + 2))
    return {line: depth for line, depth in cuts.items() if line not in inside}


def _parse(source: str) -> Node:
    # A lone surrogate has no UTF-8 form.
    data = source.encode(errors="replace")
    return Parser(Language(tree_sitter_python.language())).parse(data).root_node
