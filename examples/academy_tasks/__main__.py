"""Run the 8 study actions on three documents, using no external service.

Run it with `uv run python -m examples.academy_tasks`. It needs no model and no network: the
fake model repeats the evidence it reads.
"""

from agentic_rag.agent.tasks import Answer, run_task

from ..toy_pipeline import DOCUMENTS, NAMESPACE, ToyPipeline
from .tasks import TASKS

QUESTIONS = {
    "derive": "Derive the relation between the block header and the nonce",
    "compare": "Compare a seed phrase with a miner fee",
}


def main() -> None:
    """Print what each action searches and the sources of its answer."""
    toy = ToyPipeline()
    toy.ingest(DOCUMENTS)
    for name, task in TASKS.items():
        question = QUESTIONS.get(name, "How do I restore a lost wallet?")
        run = run_task(task, NAMESPACE, question, retriever=toy.retriever, llm=toy.llm)
        print(f"{name}: searches {list(task.queries(question))}")
        for piece in run.pieces:
            if isinstance(piece, Answer):
                for source in piece.sources:
                    print(f"  {source.anchor.doc_name}, {source.anchor.citation_label}")


if __name__ == "__main__":
    main()
