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
    rows = []
    for limit in (50, 100, 200, 300, 400, 500, 600, 800, 1000, 1500, 2000, 4000):
        for _ in range(3):
            start = time.monotonic()
            try:
                outcome = f"{len(ProcessParser(PdfParser(), 60, limit).parse(path).blocks)} blocks"
            except Exception as error:
                outcome = f"{type(error).__name__}: {error}"
            rows.append(f"{limit} MB, {time.monotonic() - start:.1f} s: {outcome}")
    warnings.warn("\n" + "\n".join(rows), stacklevel=1)
