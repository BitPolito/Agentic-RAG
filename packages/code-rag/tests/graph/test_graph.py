from pathlib import Path
from textwrap import dedent

import pytest
from agentic_rag_code.adapters.sqlite import SqliteCodeGraphStore
from agentic_rag_code.graph import build_graph
from agentic_rag_code.parsers import typescript
from agentic_rag_code.parsers.python import extract
from agentic_rag_code.types import Edge, EdgeType, SymbolKind

CALLS = EdgeType.CALLS

# A repository with the cases that a real one mixes.
FIXTURE = {
    "pkg/__init__.py": "from .tools import make as build\n",
    "pkg/a.py": """
        import json
        from pkg import build
        from . import tools
        from .shapes import Square

        def f(items):
            helper()
            build()
            tools.make()
            square = Square(1)
            square.area()
            json.dumps(items)
            len(items)
            f(items)

        def helper(): ...

        def unrelated():
            Square(2)
        """,
    "pkg/tools.py": "def make(): ...\n",
    "pkg/shapes.py": """
        class Shape:
            def area(self): ...

        class Square(Shape):
            def __init__(self, side):
                self.check(side)

            def check(self, side):
                self.area()
        """,
    "pkg/broken.py": """
        from .a import f

        def before():
            f()

        def (:

        def after():
            before()
        """,
}


def build(files: dict[str, str]) -> dict[str, list[Edge]]:
    parsed = [extract(path, dedent(source)) for path, source in files.items()]
    return {path: edges for path, (_, edges) in build_graph("fixture", parsed).items()}


def targets(edges: list[Edge], type_: EdgeType = CALLS) -> list[str]:
    """Return the targets, with a question mark in front of the unresolved ones."""
    return [
        f"?{edge.target}" if edge.unresolved else edge.target.removeprefix("fixture:")
        for edge in edges
        if edge.type is type_
    ]


def call_target(source: str, **others: str) -> str:
    """Return the target of the only call in `pkg/a.py`."""
    files = {f"pkg/{name}.py": text for name, text in others.items()}
    found = targets(build({"pkg/__init__.py": "", **files, "pkg/a.py": source})["pkg/a.py"])
    (target,) = [target for target in found if target not in ("?super", "?y")]
    return target


def test_neighbors_are_exactly_the_callees_of_the_function(tmp_path: Path) -> None:
    store = SqliteCodeGraphStore(tmp_path / "graph.db")
    files = [extract(path, dedent(source)) for path, source in FIXTURE.items()]
    for path, (symbols, edges) in build_graph("fixture", files).items():
        store.replace("fixture", path, symbols, edges)

    found = store.neighbors("fixture", "fixture:pkg/a.py::f", {CALLS}, 1)
    assert [symbol.id for symbol in found] == [
        "fixture:pkg/a.py::helper",
        "fixture:pkg/shapes.py::Square",
        "fixture:pkg/tools.py::make",
    ]
    callers = store.neighbors("fixture", "fixture:pkg/a.py::f", {CALLS}, 1, direction="in")
    assert [symbol.id for symbol in callers] == ["fixture:pkg/broken.py::before"]

    unresolved = [edge for edge in store.edges("fixture", "pkg/a.py") if edge.unresolved]
    assert {edge.target for edge in unresolved if edge.type is CALLS} == {
        "square.area",
        "json.dumps",
        "len",
    }


def test_every_call_and_import_becomes_one_edge() -> None:
    for path, edges in build(FIXTURE).items():
        file = extract(path, dedent(FIXTURE[path]))
        calls = [edge for edge in edges if edge.type is CALLS]
        assert [(edge.source.split("::")[1], edge.line) for edge in calls] == [
            (call.scope, call.line) for call in file.calls
        ]
        assert len(targets(edges, EdgeType.IMPORTS)) == len(file.imports)


def test_symbols_keep_their_place_in_the_source() -> None:
    file = extract("pkg/shapes.py", dedent(FIXTURE["pkg/shapes.py"]))
    symbols, edges = build_graph("fixture", [file])["pkg/shapes.py"]
    area = symbols[2]
    assert (area.id, area.kind) == ("fixture:pkg/shapes.py::Shape.area", SymbolKind.METHOD)
    assert (area.path, area.qualified_name) == ("pkg/shapes.py", "Shape.area")
    assert (area.line_start, area.line_end) == (3, 3)
    assert Edge("fixture:pkg/shapes.py::Shape", EdgeType.DEFINES, area.id, 3) in edges


def test_a_file_with_a_syntax_error_keeps_its_other_edges() -> None:
    assert targets(build(FIXTURE)["pkg/broken.py"])[:1] == ["pkg/a.py::f"]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("from .b import f\nf()", "pkg/b.py::f"),
        ("from .b import f as g\ng()", "pkg/b.py::f"),
        ("from . import b\nb.f()", "pkg/b.py::f"),
        ("from . import b as c\nc.f()", "pkg/b.py::f"),
        ("from pkg.b import f\nf()", "pkg/b.py::f"),
        ("import pkg.b\npkg.b.f()", "pkg/b.py::f"),
        ("import pkg.b as c\nc.f()", "pkg/b.py::f"),
        ("from .b import *\nf()", "pkg/b.py::f"),
        ("from .b import C\nC.make()", "pkg/b.py::C.make"),
        ("def g():\n    from .b import f\n    f()", "pkg/b.py::f"),
        ("if TYPE_CHECKING:\n    from .b import f\ndef g():\n    f()", "pkg/b.py::f"),
        ("from .b import f\nf = wrap\ndef g():\n    f()", "?f"),
        ("from .b import absent\nabsent()", "?absent"),
        ("from .b import VALUE\nVALUE()", "?VALUE"),
        ("from ..b import f\nf()", "?f"),
        ("from ...b import f\nf()", "?f"),
        ("from .b import *\n_private()", "?_private"),
        ("from .b import *\nfrom os.path import *\nf()", "?f"),
        ("import b\nb.f()", "?b.f"),
        ("import pkg.b\npkg.b()", "?pkg.b"),
        ("import requests\nrequests.get()", "?requests.get"),
    ],
)
def test_calls_through_imports(source: str, expected: str) -> None:
    b = "VALUE = 1\ndef f(): ...\ndef _private(): ...\nclass C:\n    def make(): ...\n"
    assert call_target(source, b=b) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("def f(): ...\ndef g(f):\n    f()", "?f"),
        ("def f(): ...\ndef g(*f):\n    f()", "?f"),
        ("def f(): ...\ndef g():\n    f = 1\n    f()", "?f"),
        ("def f(): ...\ndef g():\n    f()\n    f: int", "?f"),
        ("def f(): ...\ndef g():\n    f += 1\n    f()", "?f"),
        ("def f(): ...\ndef g():\n    type f = int\n    f()", "?f"),
        ("def f(): ...\ndef g():\n    for x, (f, y) in z:\n        f()", "?f"),
        ("def f(): ...\ndef g():\n    with x as f:\n        f()", "?f"),
        ("def f(): ...\ndef g():\n    try: ...\n    except E as f:\n        f()", "?f"),
        ("def f(): ...\ndef g():\n    (f := 1)\n    f()", "?f"),
        ("def f(): ...\ndef g():\n    match x:\n        case [f]:\n            f()", "?f"),
        ("def f(): ...\ndef g():\n    return [f() for f in x]", "?f"),
        ("def f(): ...\ndef g():\n    return lambda f: f()", "?f"),
        ("def f(): ...\ndef g():\n    global f\n    f = 1\ndef h():\n    f()", "?f"),
        ("def g():\n    def f(): ...\n    def h():\n        nonlocal f\n    f()", "?f"),
        ("def f(): ...\ndef g(f):\n    def h():\n        f()", "?f"),
        ("def f(): ...\ndef g():\n    f.x = 1\n    f()", "pkg/a.py::f"),
        ("def f(): ...\ndef g():\n    x[f] = 1\n    f()", "pkg/a.py::f"),
        ("def f(): ...\ndef g(x: f = f):\n    f()", "pkg/a.py::f"),
        ("def f(): ...\ndef g():\n    def f(): ...\n    f()", "pkg/a.py::g.<locals>.f"),
        ("def f(): ...\ndef g():\n    from .b import f\n    f()", "pkg/b.py::f"),
        ("from .b import f\ndef g():\n    def f(): ...\n    f()", "pkg/a.py::g.<locals>.f"),
        ("from .b import f\ndef f(): ...\ndef g():\n    f()", "?f"),
        ("try:\n    from .b import f\nexcept E:\n    from x import f\ndef g():\n    f()", "?f"),
        ("class C:\n    def f(self): ...\n    def g(self):\n        f()", "?f"),
        ("class C:\n    def f(): ...\n    x = f()", "pkg/a.py::C.f"),
        ("@classmethod\ndef g(cls):\n    cls()", "?cls"),
    ],
)
def test_the_nearest_scope_decides_what_a_name_means(source: str, expected: str) -> None:
    assert call_target(source, b="def f(): ...") == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("def f(): ...\ndef f(): ...\ndef g():\n    f()", "pkg/a.py::f"),
        ("def f(): ...\ndef f(): ...\nf()", "pkg/a.py::f"),
        ("def f(): ...\nf()\ndef f(): ...", "?f"),
        ("def g():\n    f()\ndef f(): ...", "pkg/a.py::f"),
        # A decorator and a default value run before the name exists.
        ("class C:\n    @x\n    @y(\n        f()\n    )\n    def f(self): ...", "?f"),
        ("def f(\n    x=f()\n): ...", "?f"),
    ],
)
def test_a_repeated_name_is_its_last_definition(source: str, expected: str) -> None:
    assert call_target(source) == expected


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("def g(self):\n    self.run()", "pkg/a.py::C.run"),
        ("def g(this):\n    this.run()", "pkg/a.py::C.run"),
        ("def g(self):\n    self.inherited()", "pkg/b.py::Base.inherited"),
        ("def g(self):\n    super().run()", "pkg/b.py::Base.run"),
        ("def g(self):\n    def h():\n        self.run()", "pkg/a.py::C.run"),
        ("@classmethod\ndef g(cls):\n    cls.run()", "pkg/a.py::C.run"),
        ("@classmethod\ndef g(cls):\n    cls()", "pkg/a.py::C"),
        ("def __new__(cls):\n    cls()", "pkg/a.py::C"),
        ("def g(self):\n    self.Inner()", "pkg/a.py::C.Inner"),
        ("def g(self):\n    self()", "?self"),
        ("@staticmethod\ndef g(x):\n    x.run()", "?x.run"),
        ("def g(self, other):\n    other.run()", "?other.run"),
        ("def g(self):\n    self = x\n    self.run()", "?self.run"),
        ("def g(self):\n    def h(self):\n        self.run()", "?self.run"),
        ("def g(self):\n    self.absent()", "?self.absent"),
        ("def g(self):\n    self.run.x()", "?self.run.x"),
        ("def g(self):\n    self.value()", "?self.value"),
        ("def g(self):\n    self.lazy()", "?self.lazy"),
        ("def g(self):\n    self.run = x\n    self.run()", "?self.run"),
        ("def g(self, other):\n    other.run = x\n    self.run()", "pkg/a.py::C.run"),
        ("run = 1\ndef g(self):\n    self.run()", "?self.run"),
    ],
)
def test_methods_through_self(body: str, expected: str) -> None:
    c = """
from .b import Base
class C(Base):
    class Inner: ...
    @property
    def value(self): ...
    @tools.lazy_property
    def lazy(self): ...
    def run(self): ...
"""
    indented = "".join(f"    {line}\n" for line in body.split("\n"))
    b = "class Base:\n    def run(self): ...\n    def inherited(self): ..."
    assert call_target(c + indented, b=b) == expected


@pytest.mark.parametrize(
    ("classes", "expected"),
    [
        ("class A:\n    def f(self): ...\nclass B(A): ...\nclass C(B[int]):", "A.f"),
        # B and D both come before A.
        (
            "class A:\n    def f(self): ...\nclass B(A): ...\n"
            "class D(A):\n    def f(self): ...\nclass C(B, D):",
            "D.f",
        ),
        ("class A:\n    def f(self): ...\nclass C(A, Unknown):", "A.f"),
        ("class B(object): ...\nclass A:\n    def f(self): ...\nclass C(B, A):", "A.f"),
        ("class A:\n    def f(self): ...\nclass C(object, metaclass=M):", None),
        ("class A:\n    def f(self): ...\nclass C(Unknown, A):", None),
        ("class A:\n    def f(self): ...\nclass C(make(A), A):", None),
        # Python refuses this one.
        ("class A:\n    def f(self): ...\nclass B(A): ...\nclass C(A, B):", None),
    ],
)
def test_inherited_methods_follow_the_order_of_python(classes: str, expected: str | None) -> None:
    source = f"{classes}\n    def g(self):\n        self.f()\n"
    calls = targets(build({"a.py": source})["a.py"])
    assert calls[-1] == (f"a.py::{expected}" if expected else "?self.f")


def test_classes_that_inherit_from_each_other_end() -> None:
    files = {
        "p/__init__.py": "",
        "p/a.py": "from .b import B\nclass A(B):\n    def g(self):\n        self.absent()",
        "p/b.py": "from .a import A\nclass B(A):\n    def g(self):\n        self.absent()",
    }
    edges = build(files)
    assert targets(edges["p/a.py"]) == targets(edges["p/b.py"]) == ["?self.absent"]


def test_very_long_chains_end_without_a_guess() -> None:
    classes = [f"class C{number}(C{number - 1}): ..." for number in range(1, 2000)]
    source = "\n".join(["class C0:\n    def f(self): ...", *classes])
    files = {"a.py": f"{source}\nclass Last(C1999):\n    def g(self):\n        self.f()"}
    files["p/__init__.py"] = ""
    files |= {f"p/m{n}.py": f"from .m{n + 1} import f\nf()" for n in range(500)}
    edges = build(files)
    assert targets(edges["a.py"]) == ["?self.f"]
    assert targets(edges["p/m0.py"]) == ["?f"]


def test_inherits_edges() -> None:
    source = """
        import abc
        from .b import Base as B
        class C(B[int], abc.ABC, make(), metaclass=M): ...
        class Same: ...
        class Same(Same): ...
        def function(): ...
        class D(function): ...
        from . import a
        class E(a.E): ...
        """
    edges = build({"p/__init__.py": "", "p/b.py": "class Base: ...", "p/a.py": source})["p/a.py"]
    assert targets(edges, EdgeType.INHERITS) == [
        "p/b.py::Base",
        "?abc.ABC",
        "?make()",
        "?Same",
        "?function",
        "?a.E",
    ]


def test_references_are_the_decorators_without_arguments() -> None:
    source = """
        def plain(f): ...
        def with_arguments(x): ...
        @plain
        @with_arguments(1)
        @functools.cache
        def f(): ...
        """
    edges = build({"a.py": source})["a.py"]
    assert targets(edges, EdgeType.REFERENCES) == ["a.py::plain", "?functools.cache"]
    assert targets(edges) == ["a.py::with_arguments"]


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("from . import b", "p/b.py::<module>"),
        ("from .b import f", "p/b.py::f"),
        ("from p import again", "p/b.py::f"),
        ("from .b import VALUE", "p/b.py::<module>"),
        ("from .b import *", "p/b.py::<module>"),
        ("import p", "p/__init__.py::<module>"),
        ("import p.b as x", "p/b.py::<module>"),
        ("from .absent import f", "?.absent.f"),
        ("from .. import f", "?..f"),
        ("from os import *", "?os.*"),
        ("import os.path", "?os.path"),
    ],
)
def test_imports_edges(statement: str, expected: str) -> None:
    files = {
        "p/__init__.py": "from .b import f as again",
        "p/b.py": "VALUE = 1\ndef f(): ...",
        "p/a.py": statement,
    }
    assert targets(build(files)["p/a.py"], EdgeType.IMPORTS) == [expected]


@pytest.mark.parametrize(
    ("path", "importer", "statement", "resolved"),
    [
        ("src/app/tool.py", "tests/t.py", "from app.tool import f", True),
        ("packages/x/src/app/tool.py", "packages/y/src/z.py", "from app.tool import f", True),
        ("deep/app/tool.py", "deep/other/t.py", "from app.tool import f", True),
        ("space/tool.py", "t.py", "from space.tool import f", True),
        ("tool.py", "tests/t.py", "from tool import f", True),
        ("lib/src/tool.py", "tests/t.py", "from tool import f", True),
        ("scripts/tool.py", "scripts/t.py", "from tool import f", True),
        # Only on the path of the scripts next to it: elsewhere this is another package.
        ("scripts/tool.py", "src/t.py", "from tool import f", False),
        ("json.py", "t.py", "from json import f", False),
    ],
)
def test_absolute_imports_find_the_folder_of_the_package(
    path: str, importer: str, statement: str, resolved: bool
) -> None:
    files = {path: "def f(): ...", importer: f"{statement}\nf()"}
    if "/app/" in path:
        files[path.replace("tool.py", "__init__.py")] = ""
    assert targets(build(files)[importer]) == [f"{path}::f" if resolved else "?f"]


def test_a_folder_without_an_init_file_is_a_package() -> None:
    files = {"a/b/c.py": "def f(): ...", "t.py": "import a.b.c\na.b.c.f()"}
    assert targets(build(files)["t.py"]) == ["a/b/c.py::f"]


def test_a_package_wins_over_a_module_with_the_same_name() -> None:
    files = {"a.py": "def f(): ...", "a/__init__.py": "def f(): ...", "t.py": "import a\na.f()"}
    assert targets(build(files)["t.py"]) == ["a/__init__.py::f"]


def test_two_packages_with_the_same_name_are_not_confused() -> None:
    files = {f"{root}/app/__init__.py": "def f(): ..." for root in ("one", "two")}
    files |= {"one/t.py": "import app\napp.f()", "t.py": "import app\napp.f()"}
    edges = build(files)
    assert targets(edges["one/t.py"]) == ["one/app/__init__.py::f"]
    assert targets(edges["t.py"]) == ["?app.f"]


def test_modules_that_import_a_name_from_each_other_end() -> None:
    files = {
        "p/__init__.py": "from .a import f\nfrom .b import *",
        "p/a.py": "from .b import f\nf()",
        "p/b.py": "from .a import f\nfrom . import *\nf()",
    }
    edges = build(files)
    assert targets(edges["p/a.py"]) == targets(edges["p/b.py"]) == ["?f"]


def test_a_submodule_can_be_named_like_the_function_it_holds() -> None:
    files = {
        "p/__init__.py": "from .run import run\nfrom . import other",
        "p/run.py": "def run(): ...",
        "p/other.py": "def run(): ...",
        "a.py": "import p\np.run()\np.other.run()",
    }
    assert targets(build(files)["a.py"]) == ["p/run.py::run", "p/other.py::run"]


def test_the_result_does_not_depend_on_the_order_of_the_files() -> None:
    assert build(FIXTURE) == build(dict(reversed(FIXTURE.items())))


def test_typescript_names_are_never_resolved_with_the_rules_of_python() -> None:
    python = {
        "config.py": "def load(): ...",
        "lib/api.py": "def get(): ...",
        "main.py": "from lib.api import get\nget()",
    }
    source = """
        import { load } from 'config';
        import { get } from 'lib/api';
        load();
        get();
        function own() {}
        own();
        @load class C extends D { own() {} field = own(); }
        class D {}
        """
    files = [extract(path, text) for path, text in python.items()]
    files += [typescript.extract(path, source) for path in ("web/a.ts", "lib/api.ts")]
    graph = build_graph("fixture", files)
    for path in ("web/a.ts", "lib/api.ts"):
        edges = graph[path][1]
        defined = targets(edges, EdgeType.DEFINES)
        assert defined == [f"{path}::{name}" for name in ("own", "C", "C.own", "D")]
        others = [edge for edge in edges if edge.type is not EdgeType.DEFINES]
        assert {edge.type for edge in others} == set(EdgeType) - {EdgeType.DEFINES}
        assert all(edge.unresolved for edge in others)
        assert targets(edges, EdgeType.IMPORTS) == ["?config.load", "?lib/api.get"]
    # The files in the other language change nothing for Python.
    assert targets(graph["main.py"][1]) == ["lib/api.py::get"]


def test_the_repository_must_be_a_slug() -> None:
    with pytest.raises(ValueError):
        build_graph("BitPolito/Agentic-RAG", [])


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # What runs is the inherited method.
        ("    if TYPE_CHECKING:\n        def run(self): ...", "pkg/b.py::Base.run"),
        ("    if typing.TYPE_CHECKING:\n        @overload\n        def run(self): ...", None),
        ("    if x:\n        if TYPE_CHECKING:\n            def run(self): ...", None),
        ("    if TYPE_CHECKING:\n        if x:\n            def run(self): ...", None),
        # These run.
        ("    if not TYPE_CHECKING:\n        def run(self): ...", "pkg/a.py::C.run"),
        ("    if x or TYPE_CHECKING:\n        def run(self): ...", "pkg/a.py::C.run"),
        ("    if TYPE_CHECKING: ...\n    else:\n        def run(self): ...", "pkg/a.py::C.run"),
        ("    if TYPE_CHECKING:\n        def run(self): ...\n    run = x", "?self.run"),
        (
            "    def run(self): ...\n    if TYPE_CHECKING:\n        def run(self): ...",
            "pkg/a.py::C.run#1",
        ),
    ],
)
def test_a_method_for_the_type_checker_does_not_hide_the_one_that_runs(
    body: str, expected: str | None
) -> None:
    source = f"from .b import Base\nclass C(Base):\n{body}\n    def g(self):\n        self.run()"
    b = "class Base:\n    def run(self): ..."
    assert call_target(source, b=b) == (expected or "pkg/b.py::Base.run")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # Nothing else has the name.
        ("class C:\n    if TYPE_CHECKING:\n        def f(self): ...\n", "pkg/a.py::C.f"),
        # The unknown class can have the method that runs.
        ("class C(Absent):\n    if TYPE_CHECKING:\n        def f(self): ...\n", "?self.f"),
        (
            "class C:\n    if TYPE_CHECKING:\n        @property\n        def f(self): ...\n",
            "?self.f",
        ),
        # The nearest of two declarations.
        (
            "class B:\n    if TYPE_CHECKING:\n        def f(self): ...\n"
            "class C(B):\n    if TYPE_CHECKING:\n        def f(self): ...\n",
            "pkg/a.py::C.f",
        ),
    ],
)
def test_a_method_only_for_the_type_checker_is_better_than_none(source: str, expected: str) -> None:
    assert call_target(f"{source}    def g(self):\n        self.f()") == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("if TYPE_CHECKING:\n    def f(): ...\n", "pkg/a.py::f"),
        ("if TYPE_CHECKING:\n    def f(): ...\nelse:\n    from .b import f\n", "pkg/b.py::f"),
        ("from .b import *\nif TYPE_CHECKING:\n    def f(): ...\n", "pkg/b.py::f"),
        ("from x import *\nif TYPE_CHECKING:\n    def f(): ...\n", "?f"),
        ("if TYPE_CHECKING:\n    def f(): ...\nelse:\n    f = x\n", "?f"),
    ],
)
def test_a_function_for_the_type_checker_gives_way_to_the_one_that_runs(
    source: str, expected: str
) -> None:
    assert call_target(f"{source}def g():\n    f()", b="def f(): ...") == expected


def test_members_of_a_class_for_the_type_checker_are_found() -> None:
    source = "if TYPE_CHECKING:\n    class C:\n        def f(): ...\ndef g():\n    C.f()"
    assert call_target(source) == "pkg/a.py::C.f"
