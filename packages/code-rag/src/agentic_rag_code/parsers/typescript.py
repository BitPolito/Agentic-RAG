"""Symbols, imports, exports and calls of a TypeScript file."""

import inspect
import re
from collections import Counter
from collections.abc import Iterator

import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from agentic_rag_code.types import (
    Binding,
    CallSite,
    ExportedName,
    FileSymbols,
    ImportedName,
    ParsedSymbol,
    SymbolKind,
)

_FUNCTIONS = ("function_declaration", "generator_function_declaration", "function_signature")
_METHODS = ("method_definition", "method_signature", "abstract_method_signature")
_FUNCTION_VALUES = ("arrow_function", "function_expression", "generator_function")
_CLASSES = ("class_declaration", "abstract_class_declaration", "class", "enum_declaration")
_NAMESPACES = ("internal_module", "module")
_TYPES = ("interface_declaration", "type_alias_declaration")
_DECLARATIONS = _FUNCTIONS + _CLASSES + _NAMESPACES + _TYPES
_DECLARATORS = ("lexical_declaration", "variable_declaration")
# The grammar reads `namespace N {}` as an expression.
_STATEMENTS = ("export_statement", "ambient_declaration", "expression_statement")
_WRAPPERS = (
    "parenthesized_expression",
    "as_expression",
    "satisfies_expression",
    "non_null_expression",
)
_PREFIXED = ("await_expression", "unary_expression")
# Nodes whose children can be separated, and clauses that continue a statement.
_BLOCKS = ("program", "statement_block", "class_body", "interface_body", "enum_body", "switch_body")
_JSX_PARTS = ("jsx_element", "jsx_self_closing_element", "jsx_expression")
_CASES = ("switch_case", "switch_default")
_CLAUSES = ("else_clause", "catch_clause", "finally_clause")
# Nodes that give a name a value, with the field that has the name.
_TARGETS = {
    "variable_declarator": "name",
    "public_field_definition": "name",
    "assignment_expression": "left",
    "augmented_assignment_expression": "left",
    "for_in_statement": "left",
    "catch_clause": "parameter",
}

# Without a limit a chain of n calls has n names of up to n parts. The graph does not follow a call
# inside a name, so the start of a longer one is of no use.
_LONGEST_NAME = 100


def extract(path: str, source: str) -> FileSymbols:
    r"""Read the symbols of a file, without running it.

    A syntax error does not stop the extraction: the code around it is still read, and
    `has_errors` is set.

    Args:
        path: Path relative to the root of the repository, with `/`. JSX is read if it ends in
            ".tsx".
        source: Text of the file. Only `\n` ends a line.
    """
    root = _parse(source, jsx=path.endswith(".tsx"))
    line_count = source.count("\n") + (not source.endswith("\n"))
    module = ParsedSymbol(SymbolKind.MODULE, "<module>", None, "", None, 1, line_count)

    symbols: list[ParsedSymbol] = []
    imports: list[ImportedName] = []
    calls: list[CallSite] = []
    bindings: list[Binding] = []
    exports: list[ExportedName] = []
    # Stacks and not recursion, because generated code can nest thousands of expressions.
    scopes: list[tuple[ParsedSymbol, list[Node]]] = [(module, [root])]
    while scopes:
        symbol, nodes = scopes.pop()
        symbols.append(symbol)
        scope = symbol.qualified_name
        definitions: list[tuple[Node, Node]] = []
        nodes.reverse()
        while nodes:
            node = nodes.pop()
            children = node.named_children
            if value := _definition(node):
                definitions.append((node, value))
                # Decorators and base classes are evaluated in this scope.
                inside = _inside(value)
                children = [*children, *value.named_children] if value != node else children
                children = [c for c in children if c not in inside and _unwrap(c) != value]
            else:
                bindings += [Binding(scope, name) for name in _bound(node)]
            imports += _imported_names(node, scope)
            if symbol is module and node.type == "export_statement":
                exports += _exported_names(node)
            if (called := _called(node)) and (callee := _callee(called)):
                calls.append(CallSite(scope, callee, called.end_point.row + 1))
            nodes += reversed(children)
        bindings += [Binding(scope, name) for name in _repeated(definitions)]
        scopes += reversed(list(_define(symbol, definitions)))
    return FileSymbols(
        path,
        tuple(symbols),
        tuple(imports),
        tuple(calls),
        root.has_error,
        tuple(bindings),
        tuple(exports),
    )


def _definition(node: Node) -> Node | None:
    """Return the function, class or type that a node gives a name to."""
    if node.type in _DECLARATIONS and node.type != "class":
        return node
    # The members of an object, an interface or a class without a name are not symbols.
    if node.type in (*_METHODS, "public_field_definition") and not _in_named_class(node):
        return None
    if node.type in _METHODS:
        return node
    if node.type in ("variable_declarator", "public_field_definition", "export_statement"):
        value = node.child_by_field_name("value")
        value = _unwrap(value) if value else None
        if value and value.type in (*_FUNCTION_VALUES, "class"):
            return value
    return None


def _repeated(definitions: list[tuple[Node, Node]]) -> list[str]:
    """Return the names that functions or classes in different blocks of a scope share."""
    # Overloads have no body, and the members of a class have no blocks around them.
    kinds = (*_FUNCTIONS[:2], *_FUNCTION_VALUES, *_CLASSES)
    counts = Counter(
        _name(node)
        for node, value in definitions
        if value.type in kinds and node.type != "public_field_definition"
    )
    return [name for name, count in counts.items() if count > 1]


def _in_named_class(member: Node) -> bool:
    class_ = member.parent.parent if member.parent else None
    if class_ is None or class_.type != "class":
        return class_ is not None and class_.type in _CLASSES
    owner = class_.parent
    while owner and owner.type in _WRAPPERS:
        owner = owner.parent
    return owner is not None and _definition(owner) == class_


def _inside(value: Node) -> list[Node]:
    """Return the nodes that belong to the symbol itself, and not to the scope around it."""
    if value.type in _FUNCTIONS + _METHODS + _FUNCTION_VALUES:
        return value.named_children  # default values are evaluated on each call
    body = value.child_by_field_name("body") or value.child_by_field_name("value")
    return [body] if body else []


def _define(
    parent: ParsedSymbol, definitions: list[tuple[Node, Node]]
) -> Iterator[tuple[ParsedSymbol, list[Node]]]:
    """Turn the definitions of one scope into symbols, each with the nodes inside it."""
    if parent.kind is SymbolKind.MODULE:
        prefix = ""
    else:
        prefix = f"{parent.qualified_name}." + (
            "" if parent.kind is SymbolKind.CLASS else "<locals>."
        )
    # A type or a namespace can share the name of a function, and a call means the function.
    plain: dict[str, Node] = {}
    weak = _TYPES + _NAMESPACES
    for node, value in definitions:
        name = _name(node)
        if value.type not in weak or name not in plain or plain[name].type in weak:
            plain[name] = node
    seen: dict[str, int] = {}
    for node, value in definitions:
        name = _name(node)
        number = ""
        if plain[name] != node:
            seen[name] = seen.get(name, 0) + 1
            number = f"#{seen[name]}"
        if value.type in _TYPES:
            kind = SymbolKind.TYPE
        elif value.type in _CLASSES + _NAMESPACES:
            kind = SymbolKind.CLASS
        elif node.type in (*_METHODS, "public_field_definition"):
            kind = SymbolKind.METHOD
        else:
            kind = SymbolKind.FUNCTION

        whole = _statement(node)
        start, docstring, decorators = _before(whole)
        decorators += [
            child
            for part in {whole, node, value}
            for child in part.children_by_field_name("decorator")
        ]
        symbol = ParsedSymbol(
            kind=kind,
            qualified_name=f"{prefix}{name}{number}",
            parent=parent.qualified_name,
            signature=_signature(node, value),
            docstring=docstring,
            line_start=start.start_point.row + 1,
            line_end=whole.end_point.row + 1,
            decorators=tuple(
                _text(decorator).removeprefix("@").strip()
                for decorator in sorted(decorators, key=lambda decorator: decorator.start_byte)
            ),
            bases=tuple(_bases(value)),
            parameters=tuple(_parameters(value)),
        )
        yield symbol, _inside(value)


def _statement(node: Node) -> Node:
    """Return the whole statement of a definition, with `export`, `declare` and `const`."""
    while parent := node.parent:
        alone = parent.type in _DECLARATORS and parent.named_child_count == 1
        if not alone and parent.type not in _STATEMENTS:
            break
        node = parent
    return node


def _before(statement: Node) -> tuple[Node, str | None, list[Node]]:
    """Return the first node, the text of the JSDoc comment and the decorators of a statement."""
    start, docstring = statement, None
    decorators = []
    node = statement.prev_named_sibling
    while node and node.type in ("comment", "decorator"):
        if node.type == "decorator":
            decorators.append(node)
            start = node
        elif _text(node).startswith("/**"):
            if docstring is not None:
                break
            lines = _text(node)[3:-2].splitlines()
            docstring = inspect.cleandoc(
                "\n".join(re.sub(r"^\s*\* ?", "", x) for x in lines)
            ).strip()
            start = node
        node = node.prev_named_sibling
    return start, docstring, decorators


def _signature(node: Node, value: Node) -> str:
    first = next(child for child in node.children if child.type != "decorator")
    body = value.child_by_field_name("body") or value.child_by_field_name("value")
    text = (node.text or b"")[first.start_byte - node.start_byte :]
    if body:
        text = text[: body.start_byte - first.start_byte]
    return text.decode().strip().removesuffix("=>").removesuffix("=").strip()


def _bases(value: Node) -> Iterator[str]:
    for child in value.named_children:
        for clause in [child, *child.named_children]:
            if clause.type == "extends_clause":
                yield _text(clause).removeprefix("extends").strip()
            elif clause.type in ("implements_clause", "extends_type_clause"):
                yield from (_text(base) for base in clause.named_children if base.type != "comment")


def _parameters(function: Node) -> Iterator[str]:
    # `x => x` has one parameter without parentheses.
    for field in ("parameters", "parameter"):
        if node := function.child_by_field_name(field):
            yield from _targets(node)


def _bound(node: Node) -> Iterator[str]:
    """Return the names that a node other than a definition gives a value to."""
    if node.type in (*_FUNCTION_VALUES, "class", "method_definition"):
        if node.type != "arrow_function":
            yield "this"
        if node.type != "method_definition" and node.child_by_field_name("name"):
            yield _name(node)
        yield from _parameters(node)
    elif node.type == "import_alias":
        yield _text(node.named_children[0])
    elif node.type in _TARGETS and not _required(node):
        target = node.child_by_field_name(_TARGETS[node.type])
        if target and node.type == "public_field_definition":
            yield _text(target)
        elif target:
            yield from _targets(target)


def _targets(node: Node) -> Iterator[str]:
    """Return the names in a list of parameters or on the left of an assignment."""
    nodes = [node]
    while nodes:
        node = nodes.pop()
        if node.type in ("identifier", "shorthand_property_identifier_pattern"):
            yield _text(node)
        elif node.type == "member_expression":
            yield _callee(node)
        elif node.type != "subscript_expression":
            fields = ["type", "key", "right", "decorator"]
            if node.type in ("required_parameter", "optional_parameter"):
                fields.append("value")
            hidden = [child for field in fields for child in node.children_by_field_name(field)]
            nodes += [child for child in reversed(node.named_children) if child not in hidden]


def _imported_names(node: Node, scope: str) -> Iterator[ImportedName]:
    line = node.start_point.row + 1
    source = node.child_by_field_name("source")
    if node.type == "variable_declarator" and (module := _required(node)):
        yield ImportedName(scope, module, None, _name(node), line)
    elif node.type == "call_expression" and (module := _loaded(node)):
        if not (node.parent and _required(node.parent)):
            yield ImportedName(scope, module, None, None, line)
    elif node.type == "import_require_clause" and source:
        yield ImportedName(scope, _unquoted(source), None, _text(node.named_children[0]), line)
    elif node.type in ("import_statement", "export_statement") and source:
        module = _unquoted(source)
        clauses = [child for child in node.named_children if child != source]
        if node.type == "import_statement" and clauses:
            clauses = clauses[0].named_children
        names = list(_clause_names(clauses))
        if not names:  # `import "x"` and `export * from "x"`
            names = [(None if node.type == "import_statement" else "*", None)]
        for name, alias in names:
            yield ImportedName(scope, module, name, alias, line, node.type == "export_statement")


def _clause_names(clauses: list[Node]) -> Iterator[tuple[str | None, str | None]]:
    for clause in clauses:
        if clause.type == "identifier":
            yield "default", _text(clause)
        elif clause.type in ("namespace_import", "namespace_export"):
            yield None, _unquoted(clause.named_children[0])
        elif clause.type in ("named_imports", "export_clause"):
            for item in clause.named_children:
                if name := item.child_by_field_name("name"):
                    alias = item.child_by_field_name("alias")
                    yield _unquoted(name), _unquoted(alias) if alias else None


def _exported_names(statement: Node) -> Iterator[ExportedName]:
    if statement.child_by_field_name("source"):
        return
    declaration = statement.child_by_field_name("declaration")
    value = statement.child_by_field_name("value")
    keywords = [child.type for child in statement.children]
    if declaration:
        while declaration.type == "ambient_declaration" and declaration.named_children:
            declaration = declaration.named_children[0]
        for name in _declared_names(declaration):
            yield ExportedName("default" if "default" in keywords else name, name)
    elif _definition(statement):
        yield ExportedName("default", "default")
    elif value and value.type == "identifier":
        yield ExportedName("default", _text(value))
    elif "=" in keywords:
        yield from (
            ExportedName("export=", _text(child))
            for child in statement.named_children
            if child.type == "identifier"
        )
    else:
        clauses = [child for child in statement.named_children if child.type == "export_clause"]
        for local, alias in _clause_names(clauses):
            yield ExportedName(alias or local or "", local or "")


def _declared_names(declaration: Node) -> Iterator[str]:
    if declaration.type in _DECLARATORS:
        for declarator in declaration.named_children:
            if name := declarator.child_by_field_name("name"):
                yield from _targets(name)
    elif declaration.type == "import_alias":
        yield _text(declaration.named_children[0])
    elif declaration.type in _DECLARATIONS:
        yield _name(declaration)


def _required(node: Node) -> str:
    """Return the module of `x = require("module")`, empty for everything else."""
    name, value = node.child_by_field_name("name"), node.child_by_field_name("value")
    simple = node.type == "variable_declarator" and name and name.type == "identifier"
    return _loaded(value) if simple and value else ""


def _loaded(call: Node) -> str:
    """Return the module of `require("module")` and `import("module")`."""
    function = call.child_by_field_name("function")
    arguments = call.child_by_field_name("arguments")
    if function is None or arguments is None or function.type not in ("identifier", "import"):
        return ""
    if _text(function) not in ("require", "import"):
        return ""
    first = arguments.named_children[0] if arguments.named_children else None
    return _unquoted(first) if first and first.type == "string" else ""


def _called(node: Node) -> Node | None:
    """Return what a call, `new` or a JSX element runs."""
    if node.type == "call_expression" and not _loaded(node):
        function = node.child_by_field_name("function")
        # The grammar reads `await f<T>()` as `(await f)<T>()`.
        while function and function.type in _PREFIXED:
            function = function.named_children[-1] if function.named_children else None
        return function
    if node.type == "new_expression":
        return node.child_by_field_name("constructor")
    if node.type in ("jsx_opening_element", "jsx_self_closing_element"):
        name = node.child_by_field_name("name")
        # <div> is a tag of the page, <Card> is a component of the code.
        if name and not (name.type == "identifier" and _text(name)[0].islower()):
            return name
    return None


def _callee(called: Node) -> str:
    """Return the dotted name of what is called, empty if no part of it has a name.

    A name over the limit keeps only its end, as if what comes before had no name.
    """
    parts: list[str] = []
    node: Node | None = called
    while node and len(parts) < _LONGEST_NAME:
        node = _unwrap(node)
        if node.type in ("identifier", "this", "super", "meta_property"):
            parts.append(_text(node))
            break
        if node.type == "member_expression":
            parts.append(f".{_name(node, 'property')}")
            node = node.child_by_field_name("object")
        elif node.children and node.children[0].type in _PREFIXED:
            break  # what `await` returns has no name
        elif node.type in ("call_expression", "new_expression"):
            parts.append("()")
            node = _called(node)
        elif node.type == "subscript_expression":
            parts.append("[]")
            node = node.child_by_field_name("object")
        else:
            break
    callee = "".join(reversed(parts))
    return callee if callee.strip("()[]") else ""


def _unwrap(node: Node) -> Node:
    """Return the expression inside parentheses and type assertions."""
    while node.type in _WRAPPERS:
        inner = next((child for child in node.named_children if child.type != "comment"), None)
        if inner is None:
            break
        node = inner
    return node


def _name(node: Node, field: str = "name") -> str:
    if node.type == "export_statement":
        return "default"
    name = node.child_by_field_name(field)
    return _text(name) if name else ""


def _unquoted(node: Node) -> str:
    text = _text(node)
    return text[1:-1] if node.type == "string" else text


def _text(node: Node) -> str:
    return (node.text or b"").decode()


def statement_lines(source: str) -> dict[int, int]:
    """Return the lines where a file can be cut without cutting a statement, with their depth.

    The depth has the same meaning as for Python. A function inside an expression, such as the
    callback of a test, can be cut between its statements too, and a JSX element between its
    children, because they can be most of a file.
    """
    root = _parse(source, jsx=True)
    if root.has_error:  # maybe a cast such as `<T>value`, which JSX does not allow
        root = _parse(source, jsx=False)
    lines = source.encode(errors="replace").split(b"\n")
    cuts: dict[int, int] = {}

    def add(node: Node, depth: int, indent: bytes = rb"[ \t]*") -> bool:
        row, column = node.start_point
        # No slice: a copy for each statement is slow when a minified file is one long line.
        start = re.match(indent, lines[row])
        if start is None or column > start.end():
            return False
        cuts[row + 1] = depth
        return True

    nodes = [(root, 0)]
    while nodes:
        node, depth = nodes.pop()
        if node.type in _CLAUSES:
            add(node, 2 * depth - 1, indent=rb"[ \t}]*")
        parts = []
        if node.type in _BLOCKS:
            parts = node.named_children
        elif node.type in _CASES:
            parts = node.children_by_field_name("body")
        elif node.type == "jsx_element":
            parts = [child for child in node.named_children if child.type in _JSX_PARTS]
        previous = ""
        for part in parts:
            if previous == "decorator" and part.type == "comment":
                continue
            alone = previous != "decorator" and add(part, 2 * depth + (previous == "comment"))
            is_note = part.type == "jsx_expression" and part.named_children[:1]
            type_ = part.named_children[0].type if is_note else part.type
            # A comment at the end of a line explains that line, not the next.
            previous = type_ if alone or type_ == "decorator" else ""
        nodes += [(child, depth + bool(parts)) for child in node.named_children]
    return cuts


def _parse(source: str, *, jsx: bool) -> Node:
    typescript = tree_sitter_typescript
    language = typescript.language_tsx() if jsx else typescript.language_typescript()
    # A lone surrogate has no UTF-8 form.
    return Parser(Language(language)).parse(source.encode(errors="replace")).root_node
