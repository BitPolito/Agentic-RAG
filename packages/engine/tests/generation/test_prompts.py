import pytest
from agentic_rag.generation.prompts import Prompt, PromptRegistry
from agentic_rag.types import Message

ANSWER = Prompt(
    name="answer",
    system='Cite the evidence. Reply as {"answer": "..."} and write prices like $5.',
    user="Evidence:\n$context\n\nQuestion: $question",
)


def test_render_puts_the_values_in_the_user_message_only() -> None:
    assert ANSWER.render(context="[ref_1] A seed.", question="What is it?") == [
        Message("system", ANSWER.system),
        Message("user", "Evidence:\n[ref_1] A seed.\n\nQuestion: What is it?"),
    ]


@pytest.mark.parametrize(
    "text", ["f(x) = {x}", "{question} {0} {", "$question ${question} $$ $5 $", r"\g<question> \1"]
)
def test_text_from_a_document_is_copied_as_it_is(text: str) -> None:
    _, user = ANSWER.render(context=text, question="SECRET")
    assert user.content == f"Evidence:\n{text}\n\nQuestion: SECRET"


@pytest.mark.parametrize(
    "variables",
    [{"question": "q"}, {"question": "q", "context": "c", "contxt": "c"}],
    ids=["missing", "not in the template"],
)
def test_render_needs_exactly_the_variables_of_the_template(variables: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="context, question"):
        ANSWER.render(**variables)


def test_a_broken_template_is_refused_when_the_prompt_is_built() -> None:
    with pytest.raises(ValueError, match="answer"):
        Prompt(name="answer", system="", user="It costs $5.")


def test_the_version_is_the_same_on_every_machine() -> None:
    # A different value here means that every cached answer is lost and old reports do not match.
    assert ANSWER.version == "9cb2274f7e6f"


def test_the_version_changes_with_the_text_and_not_with_the_name() -> None:
    texts = [("ab", "c"), ("a", "bc"), ("ab", "d"), ("b", "c")]
    versions = {Prompt("answer", system, user).version for system, user in texts}
    assert len(versions) == len(texts)
    assert Prompt("other", "ab", "c").version == Prompt("answer", "ab", "c").version


def test_registry_finds_a_prompt_by_name() -> None:
    other = Prompt("summary", "Summarise.", "$context")
    registry = PromptRegistry([ANSWER, other])
    assert registry.get("answer") is ANSWER
    assert registry.get("summary") is other


def test_registry_refuses_an_unknown_prompt() -> None:
    with pytest.raises(ValueError, match=r"'anwser'.*answer"):
        PromptRegistry([ANSWER]).get("anwser")


def test_registry_refuses_two_prompts_with_the_same_name() -> None:
    with pytest.raises(ValueError, match="'answer'"):
        PromptRegistry([ANSWER, Prompt("answer", "Other.", "$question")])
