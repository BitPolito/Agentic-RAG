import ast
import re
import time
from pathlib import Path

import pytest
from agentic_rag.config import EvidenceConfig
from agentic_rag.evidence.builder import EvidencePackBuilder
from agentic_rag.ports import TokenCounter
from agentic_rag.types import BlockKind, IngestResult, ScoredChunk
from agentic_rag_code.chunking import chunk_file, code_anchor
from agentic_rag_code.graph import build_graph
from agentic_rag_code.parsers import typescript
from agentic_rag_code.parsers.python import extract, statement_lines

SAMPLE = (Path(__file__).parent / "parsers" / "sample.py.txt").read_text(encoding="utf-8")


class WordCounter:
    """Every word and every symbol is a token."""

    def count(self, text: str) -> int:
        return len(re.findall(r"\w+|[^\w\s]", text))


class CharacterCounter:
    def count(self, text: str) -> int:
        return len(text)


WORDS = WordCounter()


def chunk(source: str, max_tokens: int = 1000, counter: TokenCounter = WORDS) -> IngestResult:
    return chunk_file(
        extract("pkg/a.py", source),
        source,
        statement_lines(source),
        repo="repo",
        namespace="repo-1a2b",
        counter=counter,
        max_tokens=max_tokens,
    )


def ranges(result: IngestResult) -> list[tuple[str, int | None, int | None]]:
    """Return the symbol and the lines of each chunk."""
    return [(c.parent_id.split("::")[1], c.line_start, c.line_end) for c in result.chunks]


def assert_exact(source: str, result: IngestResult) -> None:
    """Every chunk is its lines, and every line with text is in a chunk."""
    lines = source.split("\n")
    covered: set[int] = set()
    for c in result.chunks:
        assert c.line_start and c.line_end
        assert c.text == "\n".join(lines[c.line_start - 1 : c.line_end])
        covered.update(range(c.line_start, c.line_end + 1))
    assert {number for number, line in enumerate(lines, 1) if line.strip()} <= covered


SOURCE = '''"""Module."""

import os
from a import (
    b,
    c,
)

LIMIT = 3


@register(
    "client",
)
class Client(Base):
    """Talks."""

    timeout = 1

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, value):
        self._name = value

    retries = 2

    class Config: strict = True


def outer():
    """Doc."""

    def inner(): return 1

    return inner


if LIMIT:
    run()
'''


def test_each_symbol_has_a_parent_with_its_whole_source() -> None:
    result = chunk(SOURCE)
    lines = SOURCE.split("\n")
    parents = {parent.id.split("::")[1]: parent for parent in result.parents}
    assert list(parents) == [
        "<module>",
        "Client",
        "Client.name#1",
        "Client.name",
        "Client.Config",
        "outer",
        "outer.<locals>.inner",
    ]
    assert parents["<module>"].text == SOURCE.removesuffix("\n")
    assert parents["Client"].text == "\n".join(lines[11:30])
    assert parents["Client.name#1"].text.startswith("    @property\n")
    assert {(p.doc_id, p.namespace) for p in result.parents} == {("pkg/a.py", "repo-1a2b")}


def test_parents_have_the_ids_of_the_graph() -> None:
    symbols, _ = build_graph("repo", [extract("pkg/a.py", SOURCE)])["pkg/a.py"]
    assert [parent.id for parent in chunk(SOURCE).parents] == [symbol.id for symbol in symbols]


def test_code_outside_the_symbols_belongs_to_its_class_or_module() -> None:
    result = chunk(SOURCE)
    assert ranges(result) == [
        ("<module>", 1, 9),
        ("<module>", 41, 42),
        ("Client", 12, 18),
        ("Client", 28, 28),
        ("Client.name#1", 20, 22),
        ("Client.name", 24, 26),
        ("Client.Config", 30, 30),
        ("outer", 33, 38),
        ("outer.<locals>.inner", 36, 36),
    ]
    assert_exact(SOURCE, result)
    assert result.warnings == []


def test_a_chunk_has_what_the_stores_need() -> None:
    first, second = chunk(SOURCE).chunks[2:4]
    assert first.id == "repo:pkg/a.py::Client@0"
    assert second.id == "repo:pkg/a.py::Client@1"
    assert first.parent_id == second.parent_id == "repo:pkg/a.py::Client"
    assert (first.doc_id, first.namespace, first.kind) == ("pkg/a.py", "repo-1a2b", BlockKind.CODE)
    assert second.token_count == WORDS.count("retries = 2")


@pytest.mark.parametrize("max_tokens", [20, 30, 60, 1000])
@pytest.mark.parametrize("source", [SOURCE, SAMPLE], ids=["valid", "with a syntax error"])
def test_chunks_are_exact_and_unique_at_any_size(source: str, max_tokens: int) -> None:
    result = chunk(source, max_tokens)
    assert_exact(source, result)
    assert len({c.id for c in result.chunks}) == len(result.chunks)
    # HybridRetriever takes a parent without the chunk for one of another version.
    parents = {parent.id: parent.text for parent in result.parents}
    assert all(c.text in parents[c.parent_id] for c in result.chunks)
    assert all(c.token_count <= max_tokens for c in result.chunks)


LONG = '''@decorate(
    1,
)
def f(
    a,
    b,
):
    """Doc."""
    first = call(
        a,
    )
    if a:
        one()
        two()
    elif b:
        # Why three.
        three(
            b,
        )
    else:
        four()
    text = """
    x = 1
    """
    for item in a: five(item)
    return first
'''


def header_and_statement_lines(source: str) -> set[int]:
    """Return, from Python's own parser, the lines after the first of a statement or a header."""
    found: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.stmt):
            decorators = [item.lineno for item in getattr(node, "decorator_list", [])]
            body = getattr(node, "body", None)
            last = node.end_lineno
            if body:
                first = [body[0], *getattr(body[0], "decorator_list", [])]
                last = min(item.lineno for item in first) - 1
            found.update(range(min([node.lineno, *decorators]) + 1, (last or 0) + 1))
    return found


@pytest.mark.parametrize("max_tokens", range(16, 78, 3))
def test_a_long_body_is_cut_between_statements(max_tokens: int) -> None:
    result = chunk(LONG, max_tokens)
    assert len(result.chunks) > 1
    assert result.warnings == []
    assert not {c.line_start for c in result.chunks} & header_and_statement_lines(LONG)
    assert_exact(LONG, result)


def test_cuts_are_at_the_outermost_level_and_as_late_as_possible() -> None:
    source = "def f():\n    a()\n    if b:\n        c()\n        d()\n    e()\n    g()\n"
    assert ranges(chunk(source, 21)) == [("f", 1, 6), ("f", 7, 7)]
    # Lines 1 to 4 fit too, but that would cut the `if`.
    assert ranges(chunk(source, 14)) == [("f", 1, 2), ("f", 3, 6), ("f", 7, 7)]


def test_a_clause_stays_with_its_statement() -> None:
    source = "a(1, 2, 3, 4)\nif b:\n    c()\nelse:\n    d()\n"
    assert ranges(chunk(source, 16)) == [("<module>", 1, 1), ("<module>", 2, 5)]


def test_code_on_the_last_line_of_another_statement_is_not_a_place_to_cut() -> None:
    source = "x = [\n    1,\n]; y = 2\ndef f(\n    a,\n    b): return a\nz = 3\n"
    assert set(statement_lines(source)) == {1, 4, 7}


def test_a_comment_stays_with_what_it_explains() -> None:
    source = "a()\nb()\n# Why c.\nc()\nd()\n"
    assert ranges(chunk(source, 12)) == [("<module>", 1, 2), ("<module>", 3, 5)]


def test_long_comments_can_be_cut_wherever_they_are() -> None:
    comments = "    # one two three\n" * 6
    source = f"if a:\n{comments}    b()\n{comments}else:\n{comments}    c()\n"
    result = chunk(source, 12)
    assert result.warnings == []
    assert_exact(source, result)


def test_a_statement_over_the_limit_is_cut_at_line_ends_with_a_warning() -> None:
    source = "a()\nTABLE = [\n" + "    1, 2, 3,\n" * 6 + "]\nb()\n"
    result = chunk(source, 20)
    assert ranges(result) == [
        ("<module>", 1, 1),
        ("<module>", 2, 4),
        ("<module>", 5, 7),
        ("<module>", 8, 10),
    ]
    assert result.warnings == ["statements over 20 tokens are cut at lines 5, 8"]
    assert_exact(source, result)


def test_a_line_over_the_limit_becomes_pieces_with_its_number() -> None:
    line = "KEY = '" + "è" * 30 + "'"
    result = chunk(f"a()\n{line}\nb()\n", 10, CharacterCounter())
    pieces = [c for c in result.chunks if c.line_start == 2]
    assert "".join(c.text for c in pieces) == line
    assert all(c.line_end == 2 and c.token_count <= 10 for c in pieces)
    assert [c.text for c in result.chunks if c not in pieces] == ["a()", "b()"]
    assert result.warnings == ["statements over 10 tokens are cut at lines 2"]


def test_a_limit_below_one_character_is_an_error() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        chunk("a()\n", 0)


@pytest.mark.parametrize("source", ["", "\n", "  \n\n"])
def test_a_file_without_code_has_a_parent_and_no_chunks(source: str) -> None:
    result = chunk(source)
    assert [parent.id for parent in result.parents] == ["repo:pkg/a.py::<module>"]
    assert result.chunks == []


def test_one_line_bodies_stay_on_their_line() -> None:
    source = "class A: x = 1\ndef f(): a(); b()\nif c: d()\n"
    assert ranges(chunk(source)) == [("<module>", 3, 3), ("A", 1, 1), ("f", 2, 2)]
    assert set(statement_lines(source)) == {1, 2, 3}


@pytest.mark.parametrize("max_tokens", [12, 1000])
def test_crlf_and_text_that_is_not_ascii_are_kept(max_tokens: int) -> None:
    source = "def perché():\r\n\tx = '日本語 🎉'\r\n\r\n\treturn però(x)\r\n\r\nè = 1\r\n"
    result = chunk(source, max_tokens)
    assert_exact(source, result)
    assert ("<module>", 6, 6) in ranges(result)
    assert result.chunks[1].text.startswith("def perché():\r\n")


def test_a_syntax_error_does_not_lose_code() -> None:
    source = "def ok():\n    a()\n\n\ndef broken(:\n    b(\n\nclass Lost\n    c()\n"
    result = chunk(source)
    assert ("ok", 1, 2) in ranges(result)
    assert_exact(source, result)


def test_the_evidence_names_file_symbol_and_lines() -> None:
    result = chunk(LONG, 40)
    hits = [ScoredChunk(c, 1.0) for c in result.chunks[1:2]]
    parents = {parent.id: parent for parent in result.parents}
    pack = EvidencePackBuilder(WORDS, code_anchor, EvidenceConfig()).build(
        "q", hits, parents, candidates=hits, dense=hits
    )
    [evidence] = pack.chunks
    anchor = evidence.anchor
    assert anchor.symbol == "repo:pkg/a.py::f"
    assert anchor.file_path == anchor.doc_name == anchor.doc_id == "pkg/a.py"
    assert anchor.line_start and anchor.line_end
    assert evidence.text == "\n".join(LONG.split("\n")[anchor.line_start - 1 : anchor.line_end])
    assert anchor.citation_label == f"pkg/a.py:{anchor.line_start}-{anchor.line_end}"
    assert pack.deduped_passages == [LONG.removesuffix("\n")]


def test_the_label_of_one_line_has_one_number() -> None:
    assert code_anchor(chunk("a()\n").chunks[0]).citation_label == "pkg/a.py:1"


TYPESCRIPT = """import { a } from './a';

/** Props. */
interface Props { title: string }

export class Store {
  items = [];

  @bound
  add(item) {
    this.items.push(item);
  }

  size = 0;
}

export default function Card({ title }: Props) {
  const open = useCallback(() => {
    a();
    a(title);
  }, [title]);
  return (
    <section>
      {/* The title. */}
      <h1>{title}</h1>
      <button onClick={open}>Perché</button>
    </section>
  );
}

describe('Card', () => {
  it('opens', () => { a(); });
});
"""


def chunk_typescript(source: str, max_tokens: int) -> IngestResult:
    return chunk_file(
        typescript.extract("a.tsx", source),
        source,
        typescript.statement_lines(source),
        repo="repo",
        namespace="repo-1a2b",
        counter=WORDS,
        max_tokens=max_tokens,
    )


def test_typescript_files_have_chunks_for_their_symbols() -> None:
    result = chunk_typescript(TYPESCRIPT, 1000)
    assert ranges(result) == [
        ("<module>", 1, 1),
        ("<module>", 31, 33),
        ("Props", 3, 4),
        ("Store", 6, 7),
        ("Store", 14, 15),
        ("Store.add", 9, 12),
        ("Card", 17, 29),
    ]
    assert_exact(TYPESCRIPT, result)


@pytest.mark.parametrize("max_tokens", [18, 20, 30, 45, 60])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_chunks_of_typescript_are_exact_at_any_size(max_tokens: int, newline: str) -> None:
    source = TYPESCRIPT.replace("\n", newline)
    result = chunk_typescript(source, max_tokens)
    assert_exact(source, result)
    assert all(c.token_count <= max_tokens for c in result.chunks)
    assert bool(result.warnings) == (max_tokens < 30)


def test_a_very_long_line_is_not_copied_for_each_statement() -> None:
    source = f"if a:\n    x = '{'a' * 5_000_000}'\n    {'b(); ' * 60_000}"
    start = time.perf_counter()
    statement_lines(source)
    # A copy for each statement is 300 GB.
    assert time.perf_counter() - start < 2


def test_a_file_with_many_classes_is_chunked_in_linear_time() -> None:
    source = "class A:\n    x = 1\n" * 25_000
    file, cuts = extract("a.py", source), statement_lines(source)
    start = time.perf_counter()
    result = chunk_file(
        file, source, cuts, repo="r", namespace="n", counter=CharacterCounter(), max_tokens=100
    )
    # Looking at every symbol for each class takes about 10 s.
    assert time.perf_counter() - start < 3
    assert len(result.chunks) == 25_000
