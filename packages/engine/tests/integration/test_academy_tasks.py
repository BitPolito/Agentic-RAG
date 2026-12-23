import hashlib
import importlib
import runpy
import socket
from collections.abc import Generator, Sequence
from pathlib import Path
from types import ModuleType

import pytest
from agentic_rag.adapters.memory import EchoLLM
from agentic_rag.agent.tasks import Answer, run_task
from agentic_rag.types import GenerationOptions, Message

ROOT = Path(__file__).parents[4]

# SHA-256 of `_SYSTEM_PROMPTS` in bitcoin-academy@b718ea9.
ACADEMY_PROMPTS = {
    "explain": "1c6ce9fe813b",
    "summarize": "3a52013699d3",
    "open_questions": "fe545b8aa828",
    "quiz": "a4ff8d5a5477",
    "oral": "c909c6bb10c2",
    "derive": "f50b7d141bdf",
    "compare": "83d5220a1249",
}


@pytest.fixture(autouse=True)
def academy(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the example must not use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.syspath_prepend(ROOT)
    return importlib.import_module("examples.academy_tasks.tasks")


def test_the_example_runs_the_8_actions(capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_module("examples.academy_tasks", run_name="__main__")

    actions = capsys.readouterr().out.split(": searches ")
    assert len(actions) == 9
    assert all(".md, paragraph" in action for action in actions[1:])
    compare = actions[-1]
    assert compare.startswith("['a seed phrase', 'a miner fee']")
    assert "wallets.md, paragraph 2" in compare  # the seed phrase
    assert "mining.md, paragraph 2" in compare  # the fee


def test_the_prompts_are_the_ones_of_academy(academy: ModuleType) -> None:
    prompts = {name: task.prompt for name, task in academy.TASKS.items() if task.prompt}
    assert {
        name: hashlib.sha256(prompt.system.encode()).hexdigest()[:12]
        for name, prompt in prompts.items()
    } == ACADEMY_PROMPTS


def test_each_action_treats_an_answer_without_citations_like_academy(
    academy: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[GenerationOptions] = []

    def stream(
        self: EchoLLM,
        messages: Sequence[Message],
        options: GenerationOptions = GenerationOptions(),
    ) -> Generator[str, None, None]:
        asked.append(options)
        yield "Wallets keep keys."

    monkeypatch.setattr(EchoLLM, "stream", stream)
    toy_pipeline = importlib.import_module("examples.toy_pipeline")
    toy = toy_pipeline.ToyPipeline()
    toy.ingest(toy_pipeline.DOCUMENTS)

    sourced, thinking = set(), set()
    for name, task in academy.TASKS.items():
        asked.clear()
        run = run_task(task, toy_pipeline.NAMESPACE, "wallet", retriever=toy.retriever, llm=toy.llm)
        *_, answer = run.pieces
        assert isinstance(answer, Answer)
        assert len(asked) == (name != "retrieve")
        if answer.sources:
            sourced.add(name)
        if any(options.thinking for options in asked):
            thinking.add(name)

    assert sourced == {"summarize", "open_questions", "retrieve"}
    assert thinking == {"derive"}


@pytest.mark.parametrize(
    ("question", "sides"),
    [
        ("UTXO vs. account model", ["UTXO", "account model"]),
        ("Compare SegWit versus Taproot", ["SegWit", "Taproot"]),
        ("SegWit compared to Taproot", ["SegWit", "Taproot"]),
        ("Compare  SegWit\nand  Taproot ?", ["SegWit", "Taproot"]),
        ("How does SegWit differ from Taproot?", ["SegWit", "Taproot"]),
        ("What is the difference between SegWit and Taproot?", ["SegWit", "Taproot"]),
        (
            "Compare Bitcoin UTXO model with Ethereum account model",
            ["Bitcoin UTXO model", "Ethereum account model"],
        ),
        ("Derive the maximum supply and its limit", ["Derive the maximum supply and its limit"]),
        ("Compare wallets", ["Compare wallets"]),
    ],
)
def test_a_question_about_two_things_becomes_two_searches(
    academy: ModuleType, question: str, sides: list[str]
) -> None:
    assert academy.two_sides(question) == sides
    assert academy.TASKS["compare"].queries is academy.TASKS["derive"].queries is academy.two_sides
