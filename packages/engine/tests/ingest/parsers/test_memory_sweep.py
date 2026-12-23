"""Temporary: what the limit of memory does to the parser of PDF files on Linux."""

import sys
import time
import warnings
from pathlib import Path

import pymupdf
import pytest
from agentic_rag.ingest.parsers.pdf import PdfParser
from agentic_rag.ingest.parsers.process import ProcessParser


@pytest.mark.skipif(sys.platform != "linux", reason="Linux only")
def test_sweep(tmp_path: Path) -> None:
    path = tmp_path / "notes.pdf"
    pdf = pymupdf.open()
    for _ in range(20):
        page = pdf.new_page()
        for line in range(35):
            page.insert_text((72, 72 + 18 * line), f"Line {line}: keys sign payments.")
    pdf.save(path)
    expected = PdfParser().parse(path)
    rows = []
    for limit in (200, 300, *range(800, 1020, 10)):
        for _ in range(2):
            start = time.monotonic()
            try:
                same = ProcessParser(PdfParser(), 60, limit).parse(path) == expected
                outcome = f"same document: {same}"
            except Exception as error:
                outcome = f"{type(error).__name__}: {error}"
            rows.append(f"{limit} MB, {time.monotonic() - start:.1f} s: {outcome}")
    warnings.warn("\n" + "\n".join(rows), stacklevel=1)
