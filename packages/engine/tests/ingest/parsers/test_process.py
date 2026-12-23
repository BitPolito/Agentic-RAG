"""Each test that parses starts a real process, which takes about a second."""

import multiprocessing
import os
import pickle
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from agentic_rag.errors import BackendUnavailable
from agentic_rag.ingest.parsers.base import Parser, UnreadableDocument
from agentic_rag.ingest.parsers.process import ProcessParser, _answer
from agentic_rag.types import Block, BlockKind, Document


def document(text: str = "") -> Document:
    block = Block(kind=BlockKind.PARAGRAPH, text=text)
    return Document(id="d", namespace="n", source_name="d", mime_type="text/plain", blocks=[block])


class UnpicklableError(Exception):
    def __init__(self, name: str, reason: str) -> None:
        super().__init__(f"{name} {reason}")


@dataclass
class Raises:
    error: Callable[[], Exception]

    def parse(self, path: Path) -> Document:
        raise self.error()


def unavailable() -> Exception:
    return BackendUnavailable("down", backend="ocr")


def unpicklable() -> Exception:
    return UnpicklableError("page 3", "is odd")


class Hangs:
    """Writes the id of its process to the file, and never returns."""

    def parse(self, path: Path) -> Document:
        path.write_text(str(os.getpid()))
        time.sleep(600)
        raise AssertionError


class EndsItsProcess:
    def parse(self, path: Path) -> Document:
        os._exit(0)


class ReturnsMuchAndDoesNotEnd:
    def parse(self, path: Path) -> Document:
        threading.Thread(target=time.sleep, args=(600,)).start()
        return document("x" * 5_000_000)


class WaitsForTheOther:
    """Returns only while another process parses the other file."""

    def parse(self, path: Path) -> Document:
        path.touch()
        while len(list(path.parent.iterdir())) < 2:
            time.sleep(0.05)
        return document(path.name)


class NeedsMemory:
    def parse(self, path: Path) -> Document:
        return document(str(len(bytearray(4_000_000_000))))


@pytest.fixture(autouse=True)
def no_process_remains() -> Iterator[None]:
    yield
    assert multiprocessing.active_children() == []


def assert_ended(pid: int) -> None:
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_a_real_pdf_gives_the_same_document_and_the_same_error(tmp_path: Path) -> None:
    import pymupdf
    from agentic_rag.ingest.parsers.pdf import PdfParser

    path = tmp_path / "keys.pdf"
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Keys sign payments.")
    pdf.new_page()
    pdf.save(path)
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf")
    # Enough for the libraries, so that this also shows that a limit of memory leaves room to work.
    parser = ProcessParser(PdfParser(), 60, 4000 if sys.platform == "linux" else None)

    assert parser.parse(path) == PdfParser().parse(path)
    with pytest.raises(UnreadableDocument) as error:
        parser.parse(broken)
    assert str(error.value) == "broken.pdf: the file is empty or not a valid PDF"


def test_a_parser_over_the_limit_of_time_is_stopped(tmp_path: Path) -> None:
    path = tmp_path / "slow.pdf"

    with pytest.raises(UnreadableDocument) as error:
        ProcessParser(Hangs(), 4).parse(path)

    assert str(error.value) == "slow.pdf: parsing took more than the 4 seconds allowed"
    assert_ended(int(path.read_text()))


def test_an_interrupted_application_leaves_no_process(tmp_path: Path) -> None:
    path = tmp_path / "slow.pdf"
    main = threading.get_ident()

    def interrupt() -> None:
        while not (path.exists() and path.read_text()):
            time.sleep(0.05)
        signal.pthread_kill(main, signal.SIGINT)

    threading.Thread(target=interrupt, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        ProcessParser(Hangs(), 60).parse(path)

    assert_ended(int(path.read_text()))


def test_the_process_ends_at_the_limit_without_the_application(tmp_path: Path) -> None:
    ours, theirs = multiprocessing.Pipe()
    process = multiprocessing.get_context("spawn").Process(
        target=_answer, args=(theirs, 1, None), daemon=True
    )
    process.start()
    ours.send_bytes(pickle.dumps((Hangs(), tmp_path / "slow.pdf")))

    process.join(30)

    assert process.exitcode == 1
    assert (tmp_path / "slow.pdf").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux has the limit of memory")
def test_a_parser_over_the_limit_of_memory_is_stopped() -> None:
    with pytest.raises(UnreadableDocument) as error:
        ProcessParser(NeedsMemory(), 60, 1000).parse(Path("large.pdf"))

    assert str(error.value) == "large.pdf: parsing needs more than the 1000 MB allowed"


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux has the limit of memory")
def test_a_library_that_gets_no_memory_makes_the_document_unreadable(tmp_path: Path) -> None:
    import pymupdf
    from agentic_rag.ingest.parsers.pdf import PdfParser

    path = tmp_path / "keys.pdf"
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Keys sign payments.")
    pdf.save(path)

    # PyMuPDF does not raise MemoryError, so the message is the parser's own or that of a crash.
    with pytest.raises(UnreadableDocument, match=r"^keys\.pdf: "):
        ProcessParser(PdfParser(), 60, 500).parse(path)


def test_a_process_that_ends_suddenly_is_an_unreadable_document() -> None:
    with pytest.raises(UnreadableDocument) as error:
        ProcessParser(EndsItsProcess(), 20).parse(Path("crash.pdf"))

    assert str(error.value) == "crash.pdf: the process that parsed the file ended without a result"


def test_a_large_document_arrives_from_a_process_that_does_not_end() -> None:
    start = time.monotonic()

    result = ProcessParser(ReturnsMuchAndDoesNotEnd(), 60).parse(Path("large.pdf"))

    assert result == document("x" * 5_000_000)
    assert time.monotonic() - start < 30


def test_the_errors_of_the_parser_arrive_unchanged() -> None:
    with pytest.raises(BackendUnavailable) as error:
        ProcessParser(Raises(unavailable), 60).parse(Path("a.pdf"))

    assert (type(error.value), str(error.value)) == (BackendUnavailable, "down")
    assert error.value.backend == "ocr"


def test_an_error_that_cannot_be_pickled_arrives_with_its_name_and_message() -> None:
    with pytest.raises(RuntimeError, match=r"^UnpicklableError: page 3 is odd$"):
        ProcessParser(Raises(unpicklable), 60).parse(Path("a.pdf"))


def test_several_threads_parse_at_the_same_time(tmp_path: Path) -> None:
    parser = ProcessParser(WaitsForTheOther(), 30)

    with ThreadPoolExecutor(2) as threads:
        documents = list(threads.map(parser.parse, [tmp_path / "a.pdf", tmp_path / "b.pdf"]))

    assert documents == [document("a.pdf"), document("b.pdf")]


@pytest.mark.parametrize(
    ("parser", "limits", "message"),
    [
        (Raises(lambda: ValueError()), {"timeout_seconds": 1}, "has to be picklable"),
        (Hangs(), {"timeout_seconds": 0}, "timeout_seconds must be positive"),
        (Hangs(), {"timeout_seconds": 1, "max_memory_mb": 0}, "max_memory_mb must be positive"),
    ],
)
def test_wrong_arguments_are_refused(parser: Parser, limits: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ProcessParser(parser, **limits)


def test_a_limit_of_memory_is_refused_where_it_does_not_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")

    with pytest.raises(ValueError, match="max_memory_mb works only on Linux, not on darwin"):
        ProcessParser(Hangs(), 1, 1000)
