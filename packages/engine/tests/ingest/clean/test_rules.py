import re

from agentic_rag.ingest.clean.rules import CleaningRule, apply_rules


def test_rules_apply_in_order_and_return_what_they_matched() -> None:
    rules = [
        CleaningRule(re.compile(r"\bcolou?r\b"), "hue"),
        CleaningRule(re.compile(r"hue\n")),
    ]

    assert apply_rules("a color\nb", rules) == ("a b", ["color", "hue"])


def test_replacement_can_use_groups() -> None:
    rule = CleaningRule(re.compile(r"(\w)-\n(\w)"), r"\1\2")

    assert apply_rules("pro-\nduce", [rule]) == ("produce", ["o-\nd"])


def test_matches_of_whitespace_alone_are_not_reported() -> None:
    assert apply_rules("a  b", [CleaningRule(re.compile(" +"), " ")]) == ("a b", [])


def test_no_rules_leave_the_text_unchanged() -> None:
    assert apply_rules("## 32", []) == ("## 32", [])
