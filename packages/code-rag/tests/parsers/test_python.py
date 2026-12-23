import time
from dataclasses import replace
from pathlib import Path

import pytest
from agentic_rag_code.parsers.python import extract
from agentic_rag_code.types import CallSite, FileSymbols, ImportedName, ParsedSymbol, SymbolKind

SAMPLE = (Path(__file__).parent / "sample.py.txt").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def sample() -> FileSymbols:
    return extract("pkg/sub/sample.py", SAMPLE)


def by_name(file: FileSymbols) -> dict[str, ParsedSymbol]:
    return {symbol.qualified_name: symbol for symbol in file.symbols}


def names(source: str) -> list[str]:
    return [symbol.qualified_name for symbol in extract("a.py", source).symbols]


def callees(source: str) -> list[tuple[str, str, int]]:
    return [(call.scope, call.callee, call.line) for call in extract("a.py", source).calls]


def test_symbols_before_a_syntax_error_are_complete(sample: FileSymbols) -> None:
    assert sample.path == "pkg/sub/sample.py"
    assert sample.has_errors
    found = [(s.qualified_name, s.kind.value, s.parent) for s in sample.symbols]
    assert found[:9] == [
        ("<module>", "module", None),
        ("Client", "class", "<module>"),
        ("Client.Config", "class", "Client"),
        ("Client.Config.check", "method", "Client.Config"),
        ("Client.name#1", "method", "Client"),
        ("Client.name", "method", "Client"),
        ("Client.fetch", "method", "Client"),
        ("Client.fetch.<locals>.decode", "function", "Client.fetch"),
        ("after", "function", "<module>"),
    ]


@pytest.mark.parametrize(
    ("name", "first", "last"),
    [
        ("Client", '@register("client"', "# Indented like the class"),
        ("Client.Config.check", "def check", "def check"),
        ("Client.name#1", "@property", "return self._name"),
        ("Client.name", "@name.setter", "self._name = value"),
        ("Client.fetch", "async def fetch(", 'return ", ".join'),
        ("Client.fetch.<locals>.decode", "def decode", "return json.loads"),
        ("after", "def after", "super().close()"),
    ],
)
def test_line_ranges_are_one_based_and_inclusive(
    sample: FileSymbols, name: str, first: str, last: str
) -> None:
    symbol = by_name(sample)[name]
    lines = SAMPLE.split("\n")[symbol.line_start - 1 : symbol.line_end]
    assert lines[0].strip().startswith(first)
    assert lines[-1].strip().startswith(last)


def test_describes_a_class(sample: FileSymbols) -> None:
    client = by_name(sample)["Client"]
    assert client.signature == "class Client(Base, Generic[T], metaclass=make_meta())"
    assert client.docstring == "Talks to the server.\n\nSecond line."
    assert client.decorators == ('register("client", retries=default_retries())', "final")
    assert client.bases == ("Base", "Generic[T]")


def test_describes_an_async_method(sample: FileSymbols) -> None:
    fetch = by_name(sample)["Client.fetch"]
    assert fetch.signature.startswith("async def fetch(\n")
    assert fetch.signature.endswith(") -> bytes")
    assert fetch.docstring == "Fetch a page."


def test_describes_the_module(sample: FileSymbols) -> None:
    module = sample.symbols[0]
    assert module.docstring == "Sample module."
    assert (module.line_start, module.line_end) == (1, len(SAMPLE.splitlines()))


def test_imports_keep_their_form_and_scope(sample: FileSymbols) -> None:
    assert sample.imports == (
        ImportedName("<module>", "__future__", "annotations", None, 3),
        ImportedName("<module>", "os.path", None, "osp", 5),
        ImportedName("<module>", "typing", "TYPE_CHECKING", None, 6),
        ImportedName("<module>", "..core", "Base", None, 8),
        ImportedName("<module>", "..core", "helper", "h", 8),
        ImportedName("<module>", ".", "*", None, 12),
        ImportedName("<module>", ".models", "User", None, 15),
        ImportedName("Client.fetch", "json", None, None, 49),
    )


def test_calls_belong_to_the_scope_that_runs_them(sample: FileSymbols) -> None:
    calls = {(call.scope, call.callee) for call in sample.calls if call.callee != "never"}
    assert calls == {
        ("<module>", "compute_limit"),
        ("<module>", "register"),
        ("<module>", "default_retries"),
        ("<module>", "make_meta"),
        ("Client", "h"),
        ("Client", "osp.join"),
        ("Client.Config.check", "validate"),
        ("Client.fetch.<locals>.decode", "json.loads"),
        ("Client.fetch", "rank"),
        ("Client.fetch", "self.session.get"),
        ("Client.fetch", "self.session.get().read"),
        ("Client.fetch", ".join"),
        ("Client.fetch", "sorted"),
        ("Client.fetch", "decode"),
        ("after", "handlers[].run"),
        ("after", "super"),
        ("after", "super().close"),
    }


def test_a_call_is_on_the_line_of_its_name() -> None:
    assert callees("(\n    query\n    .where(\n        a()\n    )\n)\n") == [
        ("<module>", "query.where", 3),
        ("<module>", "a", 4),
    ]


def test_parentheses_and_stars_do_not_hide_a_name() -> None:
    assert callees("(a.b)(1)\n[*c.d(2)]\n") == [
        ("<module>", "a.b", 1),
        ("<module>", "c.d", 2),
    ]


def test_calls_without_a_name_are_left_out_but_not_the_ones_inside() -> None:
    assert callees("(lambda: f())()\n(a or b)()\n") == [("<module>", "f", 1)]


@pytest.mark.parametrize("broken", ["def (:\n", "class\n", "x = (\n", "def f(\n", "@\n", "\x00"])
def test_a_syntax_error_keeps_what_comes_before(broken: str) -> None:
    file = extract("a.py", f"def ok():\n    g()\n\n\n{broken}")
    assert file.has_errors
    assert "ok" in by_name(file)
    assert CallSite("ok", "g", 2) in file.calls


@pytest.mark.parametrize(
    ("source", "last"), [("", 1), ("\n", 1), ("x = 1", 1), ("x = 1\ny = 2\n", 2)]
)
def test_a_file_without_definitions_is_only_a_module(source: str, last: int) -> None:
    module = ParsedSymbol(SymbolKind.MODULE, "<module>", None, "", None, 1, last)
    file = replace(extract("a.py", source), bindings=())
    assert file == FileSymbols("a.py", (module,), (), (), has_errors=False)


def test_crlf_and_tabs_do_not_move_lines() -> None:
    source = 'def f():\r\n\t"""Doc.\r\n\r\n\tMore.\r\n\t"""\r\n\tg()\r\n\r\ndef h(): pass\r\n'
    _, f, h = extract("a.py", source).symbols
    assert (f.line_start, f.line_end, f.docstring) == (1, 6, "Doc.\n\nMore.")
    assert (f.signature, h.line_start, h.line_end) == ("def f()", 8, 8)
    assert callees(source) == [("f", "g", 6)]


def test_text_that_is_not_ascii_does_not_move_offsets() -> None:
    source = "è = '日本語 🎉'\nclass Città(Énorme):\n    def perché(self, x='è'): return però(x)\n"
    file = extract("a.py", source)
    _, city, why = file.symbols
    assert (city.qualified_name, city.bases) == ("Città", ("Énorme",))
    assert (why.qualified_name, why.signature) == ("Città.perché", "def perché(self, x='è')")
    assert file.calls == (CallSite("Città.perché", "però", 3),)


def test_names_are_compared_as_python_does() -> None:
    file = extract("a.py", "def ﬁle(): pass\ndef file(): pass\nﬁle()\n")
    assert [symbol.qualified_name for symbol in file.symbols[1:]] == ["file#1", "file"]
    assert file.calls[0].callee == "file"


def test_repeated_names_are_numbered_and_the_last_keeps_its_name() -> None:
    source = """
if FAST:
    class C:
        def m(self): ...
else:
    class C:
        def m(self): ...
        def m(self): ...
def f(): ...
def f():
    def C(): ...
"""
    assert names(source) == [
        "<module>",
        "C#1",
        "C#1.m",
        "C",
        "C.m#1",
        "C.m",
        "f#1",
        "f",
        "f.<locals>.C",
    ]


@pytest.mark.parametrize(
    ("literal", "expected"),
    [
        ("r'a\\d'", "a\\d"),
        ("'a' 'b'", "ab"),
        ("b'a'", None),
        ("f'{a}'", None),
        ("x", None),
    ],
)
def test_only_a_string_is_a_docstring(literal: str, expected: str | None) -> None:
    assert extract("a.py", f"def f():\n    {literal}\n").symbols[1].docstring == expected


def test_a_comment_can_come_before_a_docstring() -> None:
    assert extract("a.py", "# Licence\n'Doc.'\n").symbols[0].docstring == "Doc."


def test_a_character_without_a_utf8_form_is_accepted() -> None:
    assert callees("x = '\udcff'; f(x)\n") == [("<module>", "f", 1)]


def test_deeply_nested_expressions_do_not_overflow_the_stack() -> None:
    source = "x = " + "f(" * 3000 + ")" * 3000 + "\ny = a" + ".b()" * 300 + "\n"
    assert len(extract("a.py", source).calls) == 3300


def test_definitions_under_type_checking_are_marked_but_not_what_is_inside_them() -> None:
    source = "if TYPE_CHECKING:\n    class A:\n        def f(): ...\ndef g(): ..."
    marked = {symbol.qualified_name: symbol.type_only for symbol in extract("a.py", source).symbols}
    assert marked == {"<module>": False, "A": True, "A.f": False, "g": False}


def test_a_long_chain_of_calls_keeps_only_the_end_of_its_names() -> None:
    start = time.perf_counter()
    found = callees("a" + ".b()" * 10_000)
    assert time.perf_counter() - start < 5
    assert len(found) == 10_000
    assert found[-1] == ("<module>", "a.b", 1)
    assert found[-50][1] == "a.b" + "().b" * 49
    assert found[-51][1] == "()" + ".b()" * 49 + ".b"
