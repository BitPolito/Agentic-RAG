import pytest
from agentic_rag_code.graph import build_graph
from agentic_rag_code.parsers.typescript import extract
from agentic_rag_code.types import EdgeType

LIB = """
export function f() {}
export class C {}
export interface T {}
export const value = 1;
export default function main() {}
function hidden() {}
export { hidden as shown };
"""


def targets(files: dict[str, str], path: str, type_: EdgeType = EdgeType.CALLS) -> list[str]:
    """Return the targets, with a question mark in front of the unresolved ones."""
    parsed = [extract(name, source) for name, source in files.items()]
    return [
        f"?{edge.target}" if edge.unresolved else edge.target.removeprefix("repo:")
        for edge in build_graph("repo", parsed)[path][1]
        if edge.type is type_
    ]


def call(source: str, **others: str) -> str:
    """Return the target of the last call in `src/a.ts`."""
    files = {f"src/{name}.ts": text for name, text in others.items()}
    return targets({"src/b.ts": LIB, **files, "src/a.ts": source}, "src/a.ts")[-1]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import { f } from './b'; f()", "src/b.ts::f"),
        ("import { f as g } from './b'; g()", "src/b.ts::f"),
        ("import main from './b'; main()", "src/b.ts::main"),
        ("import any, { f } from './b'; any()", "src/b.ts::main"),
        ("import { default as g } from './b'; g()", "src/b.ts::main"),
        ("import { shown } from './b'; shown()", "src/b.ts::hidden"),
        ("import * as b from './b'; b.f()", "src/b.ts::f"),
        ("import * as b from './b'; b.default()", "src/b.ts::main"),
        ("import b = require('./b'); b.f()", "src/b.ts::f"),
        ("const b = require('./b'); b.f()", "src/b.ts::f"),
        ("import { C } from './b'; new C()", "src/b.ts::C"),
        ("import { hidden } from './b'; hidden()", "?hidden"),
        ("import { value } from './b'; value()", "?value"),
        ("import { value } from './b'; value.f()", "?value.f"),
        ("import { f } from './b'; f.call()", "?f.call"),
        ("import { T } from './b'; T()", "?T"),
        ("import { f } from './absent'; f()", "?f"),
        ("import { f } from 'b'; f()", "?f"),
        ("import { f } from '../../b'; f()", "?f"),
        ("import './b'; f()", "?f"),
        ("export { f } from './b'; f()", "?f"),
        ("function g() { import('./b'); f() }", "?f"),
    ],
)
def test_calls_through_imports(source: str, expected: str) -> None:
    assert call(source) == expected


@pytest.mark.parametrize(
    ("written", "files", "expected"),
    [
        ("./b", ["src/b.ts", "src/b.tsx", "src/b/index.ts"], "src/b.ts"),
        ("./b", ["src/b.tsx", "src/b.d.ts"], "src/b.tsx"),
        ("./b", ["src/b.d.ts", "src/b/index.ts"], "src/b.d.ts"),
        ("./b", ["src/b/index.tsx"], "src/b/index.tsx"),
        ("./b", ["src/b/index.d.ts"], "src/b/index.d.ts"),
        ("./b.js", ["src/b.ts"], "src/b.ts"),
        ("./b.jsx", ["src/b.tsx"], "src/b.tsx"),
        ("./b.ts", ["src/b.ts"], "src/b.ts"),
        ("./b.config", ["src/b.config.ts", "src/b.ts"], "src/b.config.ts"),
        ("..", ["index.ts", "src/index.ts"], "index.ts"),
        ("./", ["index.ts", "src/index.ts"], "src/index.ts"),
        ("../lib/b", ["lib/b.ts"], "lib/b.ts"),
        ("./b.css", ["src/b.ts"], None),
    ],
)
def test_the_file_a_relative_module_means(
    written: str, files: list[str], expected: str | None
) -> None:
    sources = {**dict.fromkeys(files, ""), "src/a.ts": f"import '{written}'"}
    found = targets(sources, "src/a.ts", EdgeType.IMPORTS)
    assert found == [f"{expected}::<module>" if expected else f"?{written}"]


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        ("export { f } from './b'", "src/b.ts::f"),
        ("export { C as f } from './b'", "src/b.ts::C"),
        ("export { default as f } from './b'", "src/b.ts::main"),
        ("export * from './b'", "src/b.ts::f"),
        ("import { f } from './b'; export { f }", "src/b.ts::f"),
        ("import { C } from './b'; export { C as f }", "src/b.ts::C"),
        # What the file itself exports comes before `export *`.
        ("export * from './b'; export function f() {}", "src/index.ts::f"),
        ("import { f } from './b'; export * from './c'", "src/c.ts::f"),
        ("export * from './b'; export * from './c'", "?f"),
        ("export * from './b'; export * from 'absent'", "src/b.ts::f"),
        ("export * from './index'; export * from './b'", "src/b.ts::f"),
        ("export { f } from './index'", "?f"),
        ("import { f } from './b'", "?f"),
        ("export { f as g } from './b'", "?f"),
    ],
)
def test_modules_that_export_the_names_of_others(index: str, expected: str) -> None:
    other = "export function f() {}"
    assert call("import { f } from '.'; f()", index=index, c=other) == expected


@pytest.mark.parametrize(
    ("index", "source", "expected"),
    [
        ("export * as b from './b'", "import { b } from '.'; b.f()", "src/b.ts::f"),
        ("import * as b from './b'; export { b }", "import { b } from '.'; b.f()", "src/b.ts::f"),
        ("export * from './b'", "import x from '.'; x()", "?x"),
        ("export { default } from './b'", "import x from '.'; x()", "src/b.ts::main"),
        ("export default class {}", "import x from '.'; new x()", "src/index.ts::default"),
        ("function g() {} export = g", "import g = require('.'); g()", "src/index.ts::g"),
        ("function g() {} export = g", "import g from '.'; g()", "src/index.ts::g"),
        ("function g() {} export { g as default }", "import x from '.'; x()", "src/index.ts::g"),
        ("export default 1", "import x from '.'; x()", "?x"),
    ],
)
def test_forms_of_export(index: str, source: str, expected: str) -> None:
    assert call(source, index=index) == expected


def test_modules_that_export_from_each_other_end() -> None:
    assert (
        call("import { f } from './x'; f()", x="export * from './y'", y="export * from './x'")
        == "?f"
    )


def test_the_result_does_not_depend_on_where_a_cycle_starts() -> None:
    files = {
        "src/x.ts": "export * from './y'; export * from './b'",
        "src/y.ts": "export * from './x'",
        "src/b.ts": LIB,
        "src/a.ts": "import { f } from './x'; import { f as g } from './y'; f(); g(); f(); g()",
    }
    assert targets(files, "src/a.ts") == ["src/b.ts::f"] * 4


def test_many_modules_that_export_from_each_other_do_not_take_more_time() -> None:
    names = [f"m{i}" for i in range(15)]
    every = "; ".join(f"export * from './{name}'" for name in names)
    assert call("import { f } from './m0'; f()", **dict.fromkeys(names, every)) == "?f"


def test_many_ways_to_the_same_export_do_not_take_more_time() -> None:
    files = {
        f"src/{side}{i}.ts": f"export * from './l{i + 1}'; export * from './r{i + 1}'"
        for i in range(40)
        for side in "lr"
    }
    files |= {"src/l40.ts": "export function f() {}", "src/r40.ts": ""}
    files["src/a.ts"] = "import { f } from './l0'; f()"
    assert targets(files, "src/a.ts") == ["src/l40.ts::f"]


def test_a_very_long_chain_of_exports_ends_without_a_guess() -> None:
    files = {f"src/m{i}.ts": f"export * from './m{i + 1}'" for i in range(3000)}
    files["src/m3000.ts"] = "export function f() {}"
    # The second search passes where the first one stopped.
    files["src/a.ts"] = "import { f } from './m2940'; import { f as g } from './m2970'; f(); g()"
    assert targets(files, "src/a.ts") == ["?f", "src/m3000.ts::f"]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("f(); function f() {}", "src/a.ts::f"),
        ("function g() { f() } const f = () => 1", "src/a.ts::f"),
        ("function f() {} function g() { function f() {} f() }", "src/a.ts::g.<locals>.f"),
        ("function f() {} function g(f) { f() }", "?f"),
        ("function f() {} function g({ f }) { f() }", "?f"),
        ("function f() {} function g() { const f = x; f() }", "?f"),
        ("function f() {} x(f => f())", "?f"),
        ("let f = () => 1; f = x; f()", "?f"),
        ("import { f } from './b'; function f() {} f()", "?f"),
        # In different blocks, and only one of them is meant.
        ("x(() => { const f = () => 2 }); x(() => { const f = () => 1; f() })", "?f"),
        ("function f() {} if (x) { function f() {} } f()", "?f"),
        ("const C = class {}; { class C {} new C() }", "?C"),
        # The last of the overloads has the body.
        ("function f(a: 1); function f(a) {} f()", "src/a.ts::f"),
        ("declare function f(a: 1); declare function f(a: 2); f()", "src/a.ts::f"),
        ("function f() {} namespace f { const a = 1 } f()", "src/a.ts::f"),
        # The members of a class have no name of their own in its methods.
        ("class C { f() {} g() { f() } }", "?f"),
        ("function f() {} class C { f() {} g() { f() } }", "src/a.ts::f"),
        ("class C { #f() {} g() { f() } }", "?f"),
        ("namespace N { export function f() {} function g() { f() } }", "src/a.ts::N.f"),
        ("namespace N { export function f() {} } N.f()", "src/a.ts::N.f"),
        ("const namespace = class { f() {} }; namespace.f()", "?namespace.f"),
        # A call never means a type.
        ("interface f {} f()", "?f"),
        ("function f() {} function g() { type f = 1; f() }", "src/a.ts::f"),
        ("interface f {} const f = x; f()", "?f"),
        ("interface f {} function f() {} f()", "src/a.ts::f"),
        ("function f() {} interface f {} f()", "src/a.ts::f"),
        ("function f() {} f().f()", "src/a.ts::f"),
        ("function f() {} (a || b).f()", "?.f"),
    ],
)
def test_the_nearest_scope_decides_what_a_name_means(source: str, expected: str) -> None:
    assert call(source) == expected


def test_jsx_elements_lead_to_their_component() -> None:
    files = {
        "ui/index.ts": "export * from './Card'; export * as forms from './Input'",
        "ui/Card.tsx": "export const Card = () => <div/>;",
        "ui/Input.tsx": "export function Input() {}",
        "app.tsx": "import { Card, forms } from './ui'; const a = <Card><forms.Input/></Card>",
    }
    assert targets(files, "app.tsx") == ["ui/Card.tsx::Card", "ui/Input.tsx::Input"]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("class A {} class D extends A {}", "src/a.ts::A"),
        ("import { C } from './b'; class D extends C<string> {}", "src/b.ts::C"),
        ("import { T } from './b'; class D implements T {}", "src/b.ts::T"),
        ("import { T } from './b'; interface D extends T {}", "src/b.ts::T"),
        ("import * as b from './b'; interface D extends b.T {}", "src/b.ts::T"),
        ("const A = x; interface A {} interface D extends A {}", "src/a.ts::A"),
        ("function A() {} class D extends A {}", "?A"),
        ("class D extends mixin(A) {}", "?mixin(A)"),
        ("class D extends Absent {}", "?Absent"),
        ("namespace N { export class D extends D {} }", "?D"),
    ],
)
def test_inherits_edges(source: str, expected: str) -> None:
    assert targets({"src/b.ts": LIB, "src/a.ts": source}, "src/a.ts", EdgeType.INHERITS) == [
        expected
    ]


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("import { f } from './b'", "src/b.ts::f"),
        ("import type { T } from './b'", "src/b.ts::T"),
        ("import * as b from './b'", "src/b.ts::<module>"),
        ("export * from './b'", "src/b.ts::<module>"),
        ("import { all } from './index'", "src/b.ts::<module>"),
        # The module has the name, and it is not a symbol.
        ("import { value } from './b'", "src/b.ts::<module>"),
        ("import { useState } from 'react'", "?react.useState"),
    ],
)
def test_imports_edges(statement: str, expected: str) -> None:
    index = "export * as all from './b'"
    files = {"src/b.ts": LIB, "src/index.ts": index, "src/a.ts": statement}
    assert targets(files, "src/a.ts", EdgeType.IMPORTS) == [expected]


def test_decorators_are_references() -> None:
    source = "import { f } from './b'; class D { @f @f() m() {} }"
    files = {"src/b.ts": LIB, "src/a.ts": source}
    assert targets(files, "src/a.ts", EdgeType.REFERENCES) == ["src/b.ts::f"]


BASE = """
export class Base {
    f() {} static f() {} #p() {} get value() {} static create = () => 1; arrow = () => 1;
}
export interface Shape { f(): void }
export interface Both extends Base {}
export const Both = x;
"""


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("class C { f() {} g() { this.f() } }", "src/a.ts::C.f"),
        ("class C { #f() {} g() { this.#f() } }", "src/a.ts::C.#f"),
        ("class C { #f(a); #f(a) {} g() { this.#f() } }", "src/a.ts::C.#f"),
        ("class C { f(a); f(a) {} g() { this.f() } }", "src/a.ts::C.f"),
        ("class C { f = () => 1; g = () => this.f() }", "src/a.ts::C.f"),
        ("class C { f() {} g() { x(() => this.f()) } }", "src/a.ts::C.f"),
        ("class C { f() {} g() { const h = async () => this.f() } }", "src/a.ts::C.f"),
        ("const C = class { f() {} g() { this.f() } }", "src/a.ts::C.f"),
        # Other functions and classes have a `this` of their own.
        ("class C { f() {} g() { function h() { this.f() } } }", "?this.f"),
        ("class C { f() {} g() { const h = function () { this.f() } } }", "?this.f"),
        ("class C { f() {} g() { x(function () { this.f() }) } }", "?this.f"),
        ("class C { f() {} g() { x({ h() { this.f() } }) } }", "?this.f"),
        ("class C { f() {} g() { x(class { h() { this.f() } }) } }", "?this.f"),
        ("class C { f() {} g() { x(function () { const h = () => this.f() }) } }", "?this.f"),
        ("class C { f() {} g() { const h = () => x(function () { this.f() }) } }", "?this.f"),
        ("class C { f() {} g() { class D { h() { this.f() } } } }", "?this.f"),
        ("class C { static f() {} static D = class { x = this.f() } }", "?this.f"),
        ("function f() {} this.f()", "?this.f"),
        ("function f() {} const g = () => this.f()", "?this.f"),
        # The value of a field, a getter or a new assignment is unknown.
        ("class C { f: any; g() { this.f() } }", "?this.f"),
        ("class C { get f() {} g() { this.f() } }", "?this.f"),
        ("class C { public set f(a) {} g() { this.f() } }", "?this.f"),
        ("class C { f() {} g() { this.f = x; this.f() } }", "?this.f"),
        ("class C { f() {} g() { x(() => { this.f = x }) } h() { this.f() } }", "?this.f"),
        ("class C { f() {} g() { this.f.call() } }", "?this.f.call"),
        ("class C { f() {} g() { this.x.f() } }", "?this.x.f"),
        ("class C { f() {} g() { this() } }", "?this"),
        # Static members are apart.
        ("class C { static f() {} g() { this.f() } }", "?this.f"),
        ("class C { f() {} static g() { this.f() } }", "?this.f"),
        ("class C { f() {} static f() {} static g() { this.f() } }", "src/a.ts::C.f"),
        ("class C { static f() {} f() {} static g() { this.f() } }", "src/a.ts::C.f#1"),
        ("class C { f = () => 1; static f = () => 2; g() { this.f() } }", "src/a.ts::C.f#1"),
        ("class C { static f() {} } C.f()", "src/a.ts::C.f"),
        ("class C { public static async f() {} } C.f()", "src/a.ts::C.f"),
        ("class C { static D = class {} } new C.D()", "src/a.ts::C.D"),
        ("class C { f() {} } C.f()", "?C.f"),
        ("class C { static f() {} } C.f.call()", "?C.f.call"),
        ("class C { static f() {} } const c = new C(); c.f()", "?c.f"),
        ("class C { static f() {} } function g(C) { C.f() }", "?C.f"),
        ("enum E { f } E.f()", "?E.f"),
        ("interface T { f(): void } T.f()", "?T.f"),
        # `this.x` outside a class says nothing about the name x.
        ("function f() {} function G() { this.f = 1 } f()", "src/a.ts::f"),
    ],
)
def test_members_of_a_class(source: str, expected: str) -> None:
    assert call(source) == expected


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("extends Base { g() { this.f() } }", "src/base.ts::Base.f#1"),
        ("extends Base { g() { super.f() } }", "src/base.ts::Base.f#1"),
        ("extends Base { f() {} g() { this.f() } }", "src/a.ts::C.f"),
        ("extends Base { f() { super.f() } }", "src/base.ts::Base.f#1"),
        ("extends Base { static g() { super.f() } }", "src/base.ts::Base.f"),
        ("extends Base { static g() {} } C.create()", "src/base.ts::Base.create"),
        ("extends Base { constructor() { super() } }", "src/base.ts::Base"),
        ("extends Base implements Shape { g() { this.arrow() } }", "src/base.ts::Base.arrow"),
        ("extends Base { g() { x({ h() { super.f() } }) } }", "?super.f"),
        ("extends Base { f: any; g() { this.f() } }", "?this.f"),
        ("extends Base { g() { this.value() } }", "?this.value"),
        ("extends Base { g() { this.absent() } }", "?this.absent"),
        ("extends Absent { g() { this.f() } }", "?this.f"),
        ("extends Absent { g() { super.f() } }", "?super.f"),
        ("extends mixin(Base) { g() { this.f() } }", "?this.f"),
        ("extends C { g() { this.f() } }", "?this.f"),
        ("implements Base { g() { this.f() } }", "?this.f"),
        ("implements Shape { g() { super() } }", "?super"),
        ("{ g() { super.f() } }", "?super.f"),
        ("{} Both.create()", "?Both.create"),
    ],
)
def test_inherited_members(body: str, expected: str) -> None:
    source = f"import {{ Base, Shape, Both }} from './base'; class C {body}"
    assert call(source, base=BASE) == expected


def test_classes_that_extend_each_other_end() -> None:
    a = "import { D } from './d'; export class C extends D { g() { this.f() } }"
    assert call(a, d="import { C } from './a'; export class D extends C {}") == "?this.f"
