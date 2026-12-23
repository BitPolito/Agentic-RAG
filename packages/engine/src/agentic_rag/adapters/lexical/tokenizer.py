"""Splits text into the words and names that keyword search compares."""

import re
import unicodedata

# Underscores around a word are emphasis. A word can end with the symbols of a name, as C++ and C#.
_WORD_PATTERN = r"[^\W_](?:\w*[^\W_])?(?:\+\+|#(?![^\W_]))?"
_NUMBER_PATTERN = r"\d+(?:[.,]\d+)+"  # 4.5 or 21,000,000
_WORD = re.compile(rf"{_NUMBER_PATTERN}|{_WORD_PATTERN}")
_COMPOUND = re.compile(rf"{_NUMBER_PATTERN}|{_WORD_PATTERN}(?:[-./&]{_WORD_PATTERN})*")
# Two lowercase letters, so that the plural in UTXOs is not a new word.
_CAMEL_CASE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z]{2})")


def tokenize(text: str) -> list[str]:
    """Return the words of a text, without case or punctuation.

    A name made of several words gives itself and then each word: OP_RETURN gives "op_return",
    "op" and "return". An exact mention therefore scores more, and a partial one still matches.
    """
    tokens: list[str] = []
    for compound in _COMPOUND.findall(unicodedata.normalize("NFKC", text)):
        forms = [compound]
        for word in _WORD.findall(compound):
            base = word.rstrip("+#")
            forms += [word, base, *_CAMEL_CASE.sub("_", base).split("_")]
        tokens += dict.fromkeys(form.casefold() for form in forms if form)
    return tokens
