"""Cleaning rules for the PDF books of BitPolito Academy, to pass to `clean_document`."""

import re

from agentic_rag.ingest.clean.rules import CleaningRule

ACADEMY_BOOK_RULES = [
    CleaningRule(re.compile(pattern, flags))
    for pattern, flags in (
        # Watermarks of book download sites.
        (r"www\.\S+\.ir\b[^\S\n]*", re.IGNORECASE),
        (r"www\.\S+\.com/?\s*\n", re.IGNORECASE),
        # "8 | Chapter 1: Introduction"
        (r"^\s*\d+\s*\|\s*Chapter[^\n]*", re.MULTILINE),
        # Invisible characters: soft hyphen, zero-width space and joiners, byte order mark.
        (r"[\u00ad\u200b\u200c\u200d\ufeff]", 0),
        # Running headers: "## 32", "## 34 T H E B O O K"
        (r"^#{1,4}\s+\d+(?:\s+(?:[A-Z]\s+)+[A-Z]+)?\s*$", re.MULTILINE),
        # Page numbers alone on a line.
        (r"^\d{1,4}\s*$", re.MULTILINE),
        # LaTeX typesetting lines: "Ammous c01.tex V1 - 03/05/2018 1:08pm Page 10"
        (r"^[A-Za-z]+\s+\w+\.tex\s+V\d+[^\n]*$", re.MULTILINE),
        # Headings made out of running headers, page labels and ornaments.
        (
            r"^[ \t]*#{1,4}[ \t]+(?:"
            r"\d+(?:[ \t]+(?:[A-Z][ \t]+)+[A-Z]+)?"  # "32", "34 T H E B O O K"
            r"|(?:[a-z]+[ \t]+)?(?:[A-Z][ \t]+){3,}[A-Z]+"  # "viii C O N T E N T S"
            r"|[ivxlcdm]+"  # "xiv"
            r"|~~[^~\n]*~~(?:[ \t]*~~[^~\n]*~~)*"  # "~~k~~"
            r")[ \t]*(?:\n|\Z)",
            re.MULTILINE,
        ),
    )
]
