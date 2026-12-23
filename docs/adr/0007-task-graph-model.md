# 0007. Task graph model

- Status: Proposed
- Date: 2026-12-23

## Context

Epic #32 needs one way to describe a task: the prompt it uses, how it searches and what it does with the answer. The spec calls it a "declarative task graph" (§5). Two applications will use it.

**Academy has 8 study actions** (`bitcoin-academy@b718ea9`, `services/ai/app/services/study_service.py`). They all run the same steps, and differ only in values:

| Action | Searches | Generates | Must cite |
|---|---|---|---|
| explain, quiz, oral | 1 | yes | yes |
| summarize, open_questions | 1 | yes | no |
| compare | 2, when the question names two things | yes | yes |
| derive | 2, when the question names two things | yes, with reasoning | yes |
| retrieve | 1 | no | yes |

None of them has a loop, or a step chosen by the model.

**The code agent of spec §6** plans, searches the code, writes a patch and runs the tests. It needs a loop: when the tests fail, it tries again with the error, a limited number of times. Academy already has a loop of this kind, in `quiz_harness.py`: it plans, writes a question, has it judged and repairs it once. It is an ordinary `for` loop.

## Options

`compare`, `quiz` and the code agent were written in three ways and run on the engine's retrieval with in-memory backends and a fake model that sends ten pieces, 50 ms apart.

### A. Plain Python: a task is data, and one function runs it

```python
@dataclass(frozen=True)
class Task:
    prompt: Prompt
    queries: Callable[[str], list[str]] = lambda question: [question]


TASKS = {"compare": Task(COMPARE, queries=two_hops), "quiz": Task(QUIZ)}


def run(task: Task, question: str, llm: LLM) -> Iterator[str]:
    pack = merge(question, [retrieve(query) for query in task.queries(question)])
    yield from llm.stream(task.prompt.render(context=format_context(pack), question=question))
```

An agent with a loop is a function of its own:

```python
def solve(issue: str, coder: Coder, attempts: int = 3) -> str | None:
    evidence = [retrieve(query) for query in coder.plan(issue)]
    failure = None
    for _ in range(attempts):
        patch = coder.patch(issue, evidence, failure)
        failure = coder.test(patch)
        if failure is None:
            return patch
    return None
```

### B. A small state graph of our own

Steps are functions that read and write a shared dictionary, and edges choose the next step.

```python
def run(self, state: State) -> Iterator[str]:
    node = self.start
    for _ in range(self.max_steps):
        yield from self.nodes[node](state)
        node = self.edges[node](state)
        if node is None:
            return
    raise RuntimeError("too many steps")


Graph(
    "plan",
    {"plan": plan, "find": find, "patch": patch, "test": test},
    {
        "plan": lambda s: "find",
        "find": lambda s: "patch",
        "patch": lambda s: "test",
        "test": lambda s: "patch" if s["failure"] and s["tries"] < attempts else None,
    },
)
```

### C. LangGraph 1.3.6

The same graph as B, with a maintained library that can also save the state after each step, resume a run and wait for a person.

```python
def write(state: Study) -> Study:
    send = get_stream_writer()
    for piece in llm.stream(prompt.render(...)):
        send(piece)
    return {}


graph = StateGraph(Study)
graph.add_node("find", find)
graph.add_node("write", write)
graph.add_edge(START, "find")
graph.add_edge("find", "write")
graph.add_edge("write", END)
```

### What was measured

All three gave the same answers, the same number of attempts and the same errors.

| | A. Plain | B. Own graph | C. LangGraph |
|---|---|---|---|
| Lines for the two actions and the code agent | 20 | 35 | 31 |
| New packages installed | 0 | 0 | 33 |
| Reader leaves after the first of 10 pieces | the model stops at once | the model stops at once | the model writes all 10 |
| State checked by mypy | yes | no, a dictionary | partly, optional keys |

The third row matters most. LangGraph runs a synchronous step in another thread, and closing its stream waits for that step to end. The `LLM` port promises that closing a stream releases the model, and Academy has just had to fix this same problem (bitcoin-academy#367). The ports are synchronous by ADR-0005. LangGraph's async mode was not tried.

## Decision

Option A. A task is a frozen dataclass, one function runs every task made of search and generation, and an agent with a loop is an ordinary Python function that uses the same parts.

B is rejected because its graph only repeats what `for` and `if` already say, and it moves values into a dictionary that mypy cannot check. C is rejected for the behaviour on closing and for its 33 packages. What it adds, saved and resumable runs, is not asked for by any issue.

## Consequences

- Spec §5 and the exit criterion of #32 say "declarative task graph". If this ADR is accepted, they become "declarative tasks".
- The next issue of #32 defines the fields of the task. Only the ones in the table above are needed for the 8 actions. It also has to decide how two searches share one token budget: the sketch just joins the two packs.
- An application can add a task without code only if it is made of search and generation. Any other sequence of steps is a new function.
- Nothing records the steps of an agent, resumes it after a crash or draws it. The benchmark needs time and memory for each step (spec §7), so the code agent has to report its steps itself.
- **When to reconsider:** a run has to survive a restart or wait for a person, or a third agent repeats the same loop. Prompts, retrieval and tasks do not depend on this choice, so only the functions with a loop would be rewritten.
