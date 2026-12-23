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
# Han, Hiragana and Katakana, with their marks of repetition and without their punctuation.
_CJK = r"\u3005-\u3007\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\U00020000-\U0003ffff"
_CJK_RUN = re.compile(rf"((?:(?=\w)[{_CJK}])+)")


def tokenize(text: str) -> list[str]:
    """Return the words of a text, without case or punctuation.

    A name made of several words gives itself and then each word: OP_RETURN gives "op_return",
    "op" and "return". An exact mention therefore scores more, and a partial one still matches.

    Chinese and Japanese do not put spaces between words. A run of their characters gives itself
    and then each pair of neighbours, so a word is found inside a sentence.
    """
    tokens: list[str] = []
    for whole in _COMPOUND.findall(unicodedata.normalize("NFKC", text)):
        # The pattern has one group, so the runs are at the odd positions.
        parts = _CJK_RUN.split(whole)
        if len(parts) > 1:
            tokens.append(whole.casefold())
        for index, part in enumerate(parts):
            if index % 2:
                if part != whole:
                    tokens.append(part)
                if len(part) > 2:
                    tokens += [part[start : start + 2] for start in range(len(part) - 1)]
                continue
            for compound in _COMPOUND.findall(part):
                forms = [compound]
                for word in _WORD.findall(compound):
                    base = word.rstrip("+#")
                    forms += [word, base, *_CAMEL_CASE.sub("_", base).split("_")]
                tokens += dict.fromkeys(form.casefold() for form in forms if form)
    return tokens
