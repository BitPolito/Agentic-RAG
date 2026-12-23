import time
from textwrap import dedent

import pytest
from agentic_rag_code.parsers.typescript import extract, statement_lines
from agentic_rag_code.types import CallSite, ExportedName, FileSymbols, ParsedSymbol, SymbolKind

COURSE_CARD = """\
import React, { useState as useValue, type ReactNode } from 'react';
import * as api from '@/lib/api';
import './card.css';
export { formatDate, default as Badge } from './shared';
export * from './types';
export * as icons from './icons';

/** What the card needs. */
interface Props<T> extends Base, Slots<T> {
  course: T;
  onOpen(id: string): void;
}

export type Loader<T> = (id: string) => Promise<T>;

/**
 * Keeps a list.
 *
 *   indented
 */
@sealed
export class Store<T extends Item> extends Base<T> implements Readable<T>, Closable {
  private items: T[] = load();

  @cached() @bound
  static async find<K>(@inject() key: K, { a, b: c = 1, ...rest }: Options = defaults()) {
    return this.items.filter((item) => item.matches<K>(key));
  }

  add = async (item: T): Promise<void> => {
    this.items.push(item);
  };
}

export const Header = <T,>({ title }: { title: T }) => <h1>{format(title)}</h1>;

// A comment that is not documentation.
export default function CourseCard({ course, onOpen }: Props<Course>) {
  const [open, setOpen] = useValue(false);
  function toggle() {
    setOpen(!open);
  }
  return (
    <Layout.Main footer={<Badge />}>
      <Header title={course.title} />
      <button onClick={() => onOpen(course.id)}>{icons.map((i) => <Icon key={i} />)}</button>
      <></>
    </Layout.Main>
  );
}
"""


@pytest.fixture(scope="module")
def card() -> FileSymbols:
    return extract("src/CourseCard.tsx", COURSE_CARD)


def by_name(file: FileSymbols) -> dict[str, ParsedSymbol]:
    return {symbol.qualified_name: symbol for symbol in file.symbols}


def names(source: str) -> list[tuple[str, str]]:
    """Return the name and kind of every symbol but the module."""
    symbols = extract("a.ts", source).symbols[1:]
    return [(symbol.qualified_name, symbol.kind.value) for symbol in symbols]


def callees(source: str, path: str = "a.ts") -> list[str]:
    return [call.callee for call in extract(path, source).calls]


def imports(source: str) -> list[tuple[str, str | None, str | None]]:
    return [(item.module, item.name, item.alias) for item in extract("a.ts", source).imports]


def exports(source: str) -> list[tuple[str, str]]:
    return [(item.name, item.local) for item in extract("a.ts", source).exports]


def bindings(source: str) -> list[tuple[str, str]]:
    return [(item.scope, item.name) for item in extract("a.ts", source).bindings]


def test_symbols_of_a_component_file(card: FileSymbols) -> None:
    assert not card.has_errors
    assert [(s.qualified_name, s.kind.value, s.parent) for s in card.symbols] == [
        ("<module>", "module", None),
        ("Props", "type", "<module>"),
        ("Loader", "type", "<module>"),
        ("Store", "class", "<module>"),
        ("Store.find", "method", "Store"),
        ("Store.add", "method", "Store"),
        ("Header", "function", "<module>"),
        ("CourseCard", "function", "<module>"),
        ("CourseCard.<locals>.toggle", "function", "CourseCard"),
    ]


@pytest.mark.parametrize(
    ("name", "first", "last"),
    [
        ("<module>", "import React", "}"),
        ("Props", "/** What", "}"),
        ("Loader", "export type", "export type"),
        ("Store", "/**", "}"),
        ("Store.find", "@cached()", "}"),
        ("Store.add", "add =", "};"),
        ("Header", "export const", "export const"),
        ("CourseCard", "export default", "}"),
        ("CourseCard.<locals>.toggle", "function toggle", "}"),
    ],
)
def test_lines_hold_the_whole_statement(
    card: FileSymbols, name: str, first: str, last: str
) -> None:
    symbol = by_name(card)[name]
    lines = COURSE_CARD.splitlines()[symbol.line_start - 1 : symbol.line_end]
    assert lines[0].strip().startswith(first)
    assert lines[-1].strip().startswith(last)


def test_describes_a_class_and_its_methods(card: FileSymbols) -> None:
    store, find = by_name(card)["Store"], by_name(card)["Store.find"]
    assert store.signature == (
        "class Store<T extends Item> extends Base<T> implements Readable<T>, Closable"
    )
    assert store.docstring == "Keeps a list.\n\n  indented"
    assert store.decorators == ("sealed",)
    assert store.bases == ("Base<T>", "Readable<T>", "Closable")
    assert find.signature.startswith("static async find<K>(")
    assert find.signature.endswith("= defaults())")
    assert find.decorators == ("cached()", "bound")
    assert find.parameters == ("key", "a", "c", "rest")


def test_describes_functions_and_types(card: FileSymbols) -> None:
    found = by_name(card)
    assert found["Props"].signature == "interface Props<T> extends Base, Slots<T>"
    assert found["Props"].bases == ("Base", "Slots<T>")
    assert found["Props"].docstring == "What the card needs."
    assert found["Loader"].signature == "type Loader<T>"
    assert found["Store.add"].signature == "add = async (item: T): Promise<void>"
    assert found["Header"].signature == "Header = <T,>({ title }: { title: T })"
    assert found["Header"].parameters == ("title",)
    assert found["CourseCard"].signature.startswith("function CourseCard(")
    assert found["CourseCard"].docstring is None


def test_calls_belong_to_the_symbol_that_runs_them(card: FileSymbols) -> None:
    assert [(call.scope, call.callee) for call in card.calls] == [
        ("Store", "load"),
        ("Store", "cached"),
        ("Store.find", "inject"),
        ("Store.find", "defaults"),
        ("Store.find", "this.items.filter"),
        ("Store.find", "item.matches"),
        ("Store.add", "this.items.push"),
        ("Header", "format"),
        ("CourseCard", "useValue"),
        ("CourseCard", "Layout.Main"),
        ("CourseCard", "Badge"),
        ("CourseCard", "Header"),
        ("CourseCard", "onOpen"),
        ("CourseCard", "icons.map"),
        ("CourseCard", "Icon"),
        ("CourseCard.<locals>.toggle", "setOpen"),
    ]


def test_imports_and_exports_of_a_component_file(card: FileSymbols) -> None:
    assert [(i.module, i.name, i.alias, i.line) for i in card.imports] == [
        ("react", "default", "React", 1),
        ("react", "useState", "useValue", 1),
        ("react", "ReactNode", None, 1),
        ("@/lib/api", None, "api", 2),
        ("./card.css", None, None, 3),
        ("./shared", "formatDate", None, 4),
        ("./shared", "default", "Badge", 4),
        ("./types", "*", None, 5),
        ("./icons", None, "icons", 6),
    ]
    assert card.exports == (
        ExportedName("Loader", "Loader"),
        ExportedName("Store", "Store"),
        ExportedName("Header", "Header"),
        ExportedName("default", "CourseCard"),
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("function* f() {}", [("f", "function")]),
        ("const f = function () {}, g = () => 1", [("f", "function"), ("g", "function")]),
        ("const f = (() => 1) as Handler", [("f", "function")]),
        ("const f = (() => 1) satisfies Handler", [("f", "function")]),
        ("f(class A { m() {} n = () => 1; })", []),
        ("const C = (class { m() {} }) as D", [("C", "class"), ("C.m", "method")]),
        ("declare module 'x' { function f(): 1 }", [("'x'", "class"), ("'x'.f", "function")]),
        ("const C = class Inner { m() {} }", [("C", "class"), ("C.m", "method")]),
        ("abstract class C { abstract m(): void }", [("C", "class"), ("C.m", "method")]),
        ("class C { #m() {} 'a-b'() {} [Symbol.iterator]() {} }", None),
        ("enum E { A = f() }", [("E", "class")]),
        ("namespace N { export function f() {} }", [("N", "class"), ("N.f", "function")]),
        ("namespace A.B { type T = 1 }", [("A.B", "class"), ("A.B.T", "type")]),
        ("declare global { interface Window {} }", [("Window", "type")]),
        ("declare function f(x: number): void", [("f", "function")]),
        ("export default () => 1", [("default", "function")]),
        ("export default function () {}", [("default", "function")]),
        ("export default class { m() {} }", [("default", "class"), ("default.m", "method")]),
        # A function inside an object or a call has no name of its own.
        ("const api = { get() {}, post: () => 1 }", []),
        ("const f = useCallback(() => 1, [])", []),
        ("interface I { m(): void }", [("I", "type")]),
    ],
)
def test_what_is_a_symbol(source: str, expected: list[tuple[str, str]] | None) -> None:
    if expected is None:
        expected = [("C", "class"), ("C.#m", "method"), ("C.'a-b'", "method")]
        expected.append(("C.[Symbol.iterator]", "method"))
    assert names(source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "function f(a: 1): void; function f(a: 2): void; function f(a: any) {}",
            ["f#1", "f#2", "f"],
        ),
        (
            "class C { m(): void; m(a?: 1) {} get v() {} set v(x) {} }",
            ["C", "C.m#1", "C.m", "C.v#1", "C.v"],
        ),
        ("interface I {} interface I {}", ["I#1", "I"]),
        # A call means the function, wherever the type is.
        ("function F() {} interface F {} type F = 1", ["F", "F#1", "F#2"]),
        ("class F {} namespace F {}", ["F", "F#1"]),
        ("type F = 1; const F = () => 1", ["F#1", "F"]),
    ],
)
def test_repeated_names_get_a_number(source: str, expected: list[str]) -> None:
    assert [name for name, _ in names(source)] == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("a?.b?.()", ["a.b"]),
        ("a!.b()", ["a.b"]),
        ("(a as B).c()", ["a.c"]),
        ("a[0].b()", ["a[].b"]),
        ("' '.trim()", [".trim"]),
        ("f()()", ["f()", "f"]),
        ("new Foo<T>(1)", ["Foo"]),
        ("new a.B", ["a.B"]),
        ("new Foo().run()", ["Foo().run", "Foo"]),
        ("tag`x`", ["tag"]),
        ("await f<T>(1)", ["f"]),
        ("!a.f<T>(1)", ["a.f"]),
        ("(await f(1)).json()", [".json", "f"]),
        ("(await f<T>(1)).json()", [".json", "f"]),
        ("(a || b)()", []),
        ("(a || b)()()", []),
        ("import.meta.glob('x')", ["import.meta.glob"]),
        ("class C extends B { m() { super.m(); this.#p() } }", ["super.m", "this.#p"]),
    ],
)
def test_names_of_what_is_called(source: str, expected: list[str]) -> None:
    assert callees(source) == expected


def test_a_base_class_belongs_to_the_scope_around_it_and_a_type_to_itself() -> None:
    file = extract("a.ts", "const C = class extends mixin() { x = f(); };\ntype T = import('t').T;")
    assert [(call.scope, call.callee) for call in file.calls] == [("<module>", "mixin"), ("C", "f")]
    assert file.imports[0].scope == "T"


def test_lines_and_signature_of_less_common_statements() -> None:
    source = """
        const f = () => 1,
          g = () => 2;
        /** Outside. */
        declare function h(): void;
        class A {
          @d
          static run = () => 1;
        }"""
    found = by_name(extract("a.ts", dedent(source)))
    assert (found["f"].line_start, found["g"].line_start) == (2, 3)
    assert (found["h"].line_start, found["h"].docstring) == (4, "Outside.")
    assert (found["A.run"].signature, found["A.run"].line_start) == ("static run = ()", 7)


def test_a_call_is_on_the_line_where_the_name_ends() -> None:
    source = "client\n  .get<T>\n  (\n    1,\n  )"
    assert extract("a.ts", source).calls == (CallSite("<module>", "client.get", 2),)


def test_only_components_are_calls_in_jsx() -> None:
    source = "<div><Card/><ui.box/><my-tag/><svg:rect/><_A></_A></div>"
    assert callees(source, "a.tsx") == ["Card", "ui.box", "_A"]


def test_jsx_is_read_only_in_tsx_files() -> None:
    assert not extract("a.tsx", "const a = <A/>;").has_errors
    assert not extract("a.ts", "const a = <A>b;").has_errors
    assert extract("a.tsx", "const a = <A>b;").has_errors


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import type { A } from 'x'", [("x", "A", None)]),
        ("import type A from 'x'", [("x", "default", "A")]),
        ("import A, * as b from 'x'", [("x", "default", "A"), ("x", None, "b")]),
        ("import { 'a-b' as c } from 'x'", [("x", "a-b", "c")]),
        ("import {} from 'x'", [("x", None, None)]),
        ("import a = require('x')", [("x", None, "a")]),
        ("const a = require('x')", [("x", None, "a")]),
        ("const { a } = require('x')", [("x", None, None)]),
        ("require('x')", [("x", None, None)]),
        ("const a = await import('./x')", [("./x", None, None)]),
        ("type A = import('x').B", [("x", None, None)]),
        ("require(name)", []),
        ("import a = N.b", []),
    ],
)
def test_forms_of_import(source: str, expected: list[tuple[str, str | None, str | None]]) -> None:
    assert imports(source) == expected
    assert "require" not in callees(source) or source == "require(name)"


def test_an_import_inside_a_function_belongs_to_it() -> None:
    (item,) = extract("a.ts", "async function f() {\n  await import('./x');\n}").imports
    assert (item.scope, item.line) == ("f", 2)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("export { a, b as c, type D, e as default }", "a:a c:b D:D default:e"),
        ("export const a = 1, { b, c: [d] } = x", "a:a b:b d:d"),
        ("export default foo", "default:foo"),
        ("export default () => 1", "default:default"),
        ("export default class A {}", "default:A"),
        ("export default f(1)", ""),
        ("export = foo", "export=:foo"),
        ("export declare function f(): void", "f:f"),
        ("export enum E {} export namespace N { export const inner = 1 }", "E:E N:N"),
        ("export import A = N.B", "A:A"),
        ("export { a } from './x'", ""),
        ("export as namespace Lib", ""),
        ("function hidden() {}", ""),
        ("export declare global {}", ""),
    ],
)
def test_forms_of_export(source: str, expected: str) -> None:
    assert " ".join(f"{name}:{local}" for name, local in exports(source)) == expected


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("const { a, b: { c }, ...d } = x, [e = y] = z;", ["a", "c", "d", "e"]),
        ("a = 1; this.run = x; [b, c.d] = y; e[f] = 1; g += 1", ["a", "this.run", "b", "c.d", "g"]),
        ("for (const a of b) {} for (c in d) {}", ["a", "c"]),
        ("try {} catch (error) {}", ["error"]),
        ("x((a, { b }) => 1); y(c => 1)", ["a", "b", "c"]),
        # Both give `this` another meaning, and an arrow function does not.
        ("x(function named(a) {}); y({ m(b) {} })", ["this", "named", "a", "this", "b"]),
        ("import a = N.b", ["a"]),
        # These are symbols, imports or nothing.
        ("const a = () => 1; function b() {} class C {}", []),
        ("const a = require('a')", []),
        ("a.b(); a++", []),
    ],
)
def test_names_that_can_hide_a_symbol(statement: str, expected: list[str]) -> None:
    assert bindings(statement) == [("<module>", name) for name in expected]


def test_bindings_belong_to_the_function_or_class_around_them() -> None:
    source = "class C { x = 1; m(p) { if (p) { const y = 1; } } }"
    assert bindings(source) == [("C", "x"), ("C.m", "y")]


@pytest.mark.parametrize("broken", ["function (", "class {", "const x = ;", "<T", "@", "\x00", "}"])
def test_a_syntax_error_keeps_what_comes_before(broken: str) -> None:
    file = extract("a.ts", f"function ok() {{\n  g();\n}}\n\n{broken}")
    assert file.has_errors
    assert by_name(file)["ok"].line_end == 3
    assert CallSite("ok", "g", 2) in file.calls


def test_crlf_and_other_line_separators_do_not_move_lines() -> None:
    source = "/**\r\n * Doc.\r\n * More.\r\n */\r\nconst f = () => {\r\n  g();\r\n};\r\n"
    file = extract("a.ts", f"const s = '\u2028\x0c';\r\n{source}")
    f = file.symbols[1]
    assert (f.line_start, f.line_end, f.docstring) == (2, 8, "Doc.\nMore.")
    assert file.calls[0].line == 7
    assert file.symbols[0].line_end == 8


def test_text_that_is_not_ascii() -> None:
    source = "/** Perché 鍵 */\nconst è = (ﬁ: 鍵) => 鍵.ñ('\ud800€');\nfunction 𠮷() {}"
    file = extract("a.ts", source)
    _, e, x = file.symbols
    assert (e.qualified_name, e.docstring, e.signature) == ("è", "Perché 鍵", "è = (ﬁ: 鍵)")
    # Unlike Python, JavaScript does not normalise names.
    assert e.parameters == ("ﬁ",)
    assert (x.qualified_name, x.line_start) == ("𠮷", 3)
    assert file.calls == (CallSite("è", "鍵.ñ", 2),)


def test_very_deep_code_does_not_fail() -> None:
    assert len(callees(f"{'f(' * 3000}{')' * 3000}")) == 3000
    assert len(callees("a" + ".b()" * 1000)) == 1000


@pytest.mark.parametrize(("source", "last"), [("", 1), ("\n", 1), ("f()", 1), ("f()\ng()\n", 2)])
def test_a_file_without_definitions_is_only_a_module(source: str, last: int) -> None:
    module = ParsedSymbol(SymbolKind.MODULE, "<module>", None, "", None, 1, last)
    assert extract("a.ts", source).symbols == (module,)


def test_only_the_nearest_jsdoc_comment_counts() -> None:
    source = """
        /** The file. */

        /** The function. */
        // tslint
        @dec
        /* plain */
        export class A {
          /** One line. */ m() {}
        }
        /* plain */
        function b() {}
        namespace N {}
        /** Of M. */
        namespace M {}
        """
    found = by_name(extract("a.ts", dedent(source)))
    assert (found["A"].docstring, found["A"].line_start) == ("The function.", 4)
    assert found["A"].decorators == ("dec",)
    assert found["A.m"].docstring == "One line."
    assert (found["b"].docstring, found["b"].line_start) == (None, 12)
    assert found["N"].docstring is None
    assert (found["M"].docstring, found["M"].line_start) == ("Of M.", 14)


def depths(source: str) -> list[int | None]:
    """Return the depth of the cut before each line, or None where a cut is wrong."""
    cuts = statement_lines(source)
    return [cuts.get(line) for line in range(1, source.count("\n") + 2)]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("a(\n  1,\n);\nb()", [0, None, None, 0]),
        ("if (a) {\n  b();\n  c();\n} else {\n  d();\n}", [0, 2, 2, 1, 2, None]),
        ("try {\n  a();\n}\ncatch {\n} finally {\n}", [0, 2, None, 1, 1, None]),
        ("if (a)\n  b();", [0, None]),
        (
            "switch (a) {\n  case 1:\n    b();\n    c();\n  default:\n    d();\n}",
            [0, 2, 4, 4, 2, 4, None],
        ),
        ("it('x', () => {\n  a();\n  b();\n});", [0, 2, 2, None]),
        ("class A {\n  x = 1;\n  m() {\n    a();\n  }\n}", [0, 2, 2, 4, None, None]),
        ("interface A {\n  b: 1;\n  c: 2;\n}\nenum E {\n  F,\n}", [0, 2, 2, None, 0, 2, None]),
        # What does not start on its own line.
        ("a(\n  1\n); b();\nc(); d()", [0, None, None, 0]),
        ("const a = `\nb();\n`;", [0, None, None]),
        # A comment goes with what follows it, and a decorator is a part of its method.
        ("a(); // One.\n// Two.\nb();\n/*\nThree. */\nc();", [0, 0, 1, 0, None, 1]),
        ("class A {\n  @b()\n  @c() // Why.\n  m() {}\n  n() {}\n}", [0, 2, None, None, 2, None]),
    ],
)
def test_lines_where_a_file_can_be_cut(source: str, expected: list[int | None]) -> None:
    assert depths(source) == expected


def test_a_jsx_element_can_be_cut_between_its_children() -> None:
    source = """const a = (
  <div
    id="x"
  >
    {/* The title. */}
    <h1>
      text
    </h1>
    <Line />
    {b && (
      <B />
    )}
  </div>
);"""
    expected = [0, None, None, None, 2, 3, None, None, 2, 2, None, None, None, None]
    assert depths(source) == expected


def test_a_cast_does_not_change_where_a_file_can_be_cut() -> None:
    assert depths("const a = <A>b;\nif (a) {\n  c();\n}\nd();") == [0, 0, 2, None, 0]


def test_a_very_long_line_is_not_copied_for_each_statement() -> None:
    source = f"x = '{'a' * 5_000_000}'; {'b(); ' * 60_000}"
    start = time.perf_counter()
    statement_lines(source)
    # A copy for each statement is 300 GB.
    assert time.perf_counter() - start < 2


def test_a_long_chain_of_calls_keeps_only_the_end_of_its_names() -> None:
    start = time.perf_counter()
    found = callees("a" + ".b()" * 10_000)
    assert time.perf_counter() - start < 5
    assert len(found) == 10_000
    assert found[-1] == "a.b"
    assert found[-50] == "a.b" + "().b" * 49
    assert found[-51] == "()" + ".b()" * 49 + ".b"


def test_only_what_is_exported_from_another_module_is_marked() -> None:
    source = "import { a } from './x'; export { b } from './x'; export * from './x'; export { a };"
    assert [(i.name, i.exported) for i in extract("a.ts", source).imports] == [
        ("a", False),
        ("b", True),
        ("*", True),
    ]
