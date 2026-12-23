"""Splits source code into the names, and the words in them, that keyword search compares."""

import re
import unicodedata

_NAME = re.compile(r"\w+(?:\.\w+)*")
_LETTERS_OR_DIGITS = re.compile(r"[^\W\d_]+|\d+")
# One capital stays with its word, as in OAuth and TKey. So does the plural in URLs.
_NEW_WORD = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z]{2})(?=[A-Z](?!s(?![a-z]))[a-z])")


def tokenize_code(text: str) -> list[str]:
    """Return the names in a text and the words they are made of, without case.

    A name gives itself and then each of its words: `HTTPServer` gives "httpserver", "http" and
    "server". An exact name therefore scores more, and a question in plain words still matches.
    A dotted name gives itself, then each name in it. Pass it to `BM25Index`.
    """
    tokens: list[str] = []
    for dotted in _NAME.findall(unicodedata.normalize("NFKC", text)):
        forms = [dotted]
        for name in dotted.split("."):
            forms.append(name)
            for run in _LETTERS_OR_DIGITS.findall(name):
                forms += _NEW_WORD.split(run)
        tokens += dict.fromkeys(form.casefold() for form in forms if form.strip("_."))
    return tokens
