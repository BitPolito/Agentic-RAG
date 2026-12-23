"""Cleaning rules supplied by the application."""

import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class CleaningRule:
    """A regular expression and the text that replaces its matches."""

    pattern: re.Pattern[str]
    replacement: str = ""


def apply_rules(text: str, rules: Iterable[CleaningRule]) -> tuple[str, list[str]]:
    """Apply rules in order. Returns the new text and the non-blank text that was matched."""
    matched: list[str] = []
    for rule in rules:
        matched += [found for match in rule.pattern.finditer(text) if (found := match[0].strip())]
        text = rule.pattern.sub(rule.replacement, text)
    return text, matched
