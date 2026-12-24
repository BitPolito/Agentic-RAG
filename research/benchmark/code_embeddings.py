# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "agentic-rag[cross-encoder]",
#     "agentic-rag-code",
#     "bm25s==0.3.17",
#     "datasets==5.2.0",
#     "numpy>=2",
#     "sentence-transformers==6.3.0",
#     "torch==2.16.0",
#     "transformers==5.27.1",
# ]
#
# [tool.uv.sources]
# agentic-rag = { path = "../../packages/engine", editable = true }
# agentic-rag-code = { path = "../../packages/code-rag", editable = true }
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Compare embedding models on finding code from a question in plain words, for issue 170.

Run one part, which downloads its dataset and its model, or print the tables of the parts:

    uv run research/benchmark/code_embeddings.py --dataset cosqa --model arctic --out part.json
    uv run research/benchmark/code_embeddings.py --table part.json ...

With --fusion a part measures the ways of `fusion.py` to put the model and BM25 together, for issue
183, and `fusion.py --table` prints the tables.

The embedder and the BM25 index are those of the engine, the tokenizer of BM25 is `tokenize_code`.
The dense search is exact, and every model runs in 32 bits. A model reads at most the first 512
tokens of a passage, BM25 reads all.

Datasets:

- cosqa: searches that people typed in a web search engine, and Python functions with their
  docstring. Computational Use of Data Agreement 1.0, which allows any use by a computer.
  Huang et al., "CoSQA: 20,000+ Web Queries for Code Search and Question Answering", ACL 2021.
- javascript: the first paragraph of the comment above a function, and JavaScript functions without
  that comment. A fixed sample of the test split. Only projects whose licence allows
  redistribution. Husain et al., "CodeSearchNet Challenge", 2019.
- typescript: commit messages, and the TypeScript file after the commit. MIT, each file under the
  licence of its project. CodeEditSearch, made from CommitPackFT: Muennighoff et al., "OctoPack",
  ICLR 2024.
"""

import argparse
import json
import resource
import shutil
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.request import urlopen
from zlib import crc32

import numpy as np
from agentic_rag.adapters.lexical.bm25 import BM25Index, count_words
from agentic_rag.adapters.local.embedder import SentenceTransformerEmbedder
from agentic_rag.types import BlockKind, Chunk, ScoredChunk
from agentic_rag_code.tokenizer import tokenize_code
from datasets import load_dataset
from fusion import METRICS, K, check, measure, normalise, possible
from fusion import rankings as fusions
from huggingface_hub import snapshot_download

COSQA = (
    "https://raw.githubusercontent.com/Jun-jie-Huang/CoCLR/"
    "14ebcacf9e9bc3e7109102632bc63047876f27d2/data/search/"
)
CODESEARCHNET = (
    "code-search-net/code_search_net",
    "bd0cf261e357a3eb5c8fba490d23ec1a1cd59555",
)
CODEEDITSEARCH = ("cassanof/CodeEditSearch", "4e51c66e0939303f6928472f13ad0848b2a3f4c0")
DATASETS = ["cosqa", "javascript", "typescript"]
# Name, revision, prefix of a query, millions of parameters, licence. No model has a prefix for a
# passage. None uses what the model publishes, which for granite, gte and crow is no prefix.
MODELS = {
    "arctic": (
        "Snowflake/snowflake-arctic-embed-xs",
        "d8c86521100d3556476a063fc2342036d45c106f",
        None,
        23,
        "Apache-2.0",
    ),
    "granite": (
        "ibm-granite/granite-embedding-small-english-r2",
        "2ab6fa8ea2d674564defd37171ae19079b864b33",
        None,
        48,
        "Apache-2.0",
    ),
    "coderank": (
        "nomic-ai/CodeRankEmbed",
        "3c4b60807d71f79b43f3c4363786d9493691f8b1",
        None,
        137,
        "MIT",
    ),
    "gte": (
        "Alibaba-NLP/gte-modernbert-base",
        "e7f32e3c00f91d699e8c43b53106206bcc72bb22",
        None,
        149,
        "Apache-2.0",
    ),
    "crow": (
        "Shuu12121/CodeSearch-ModernBERT-Crow-Plus",
        "96ff525a7aa3bf8bfa90d77337c2b24bd45229af",
        None,
        152,
        "Apache-2.0",
    ),
    # The card asks for an instruction that describes the task. The published one is for the web.
    "qwen": (
        "Qwen/Qwen3-Embedding-0.6B",
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "Instruct: Given a question in plain words, retrieve the code that answers it\nQuery:",
        596,
        "Apache-2.0",
    ),
}
REFERENCES = ["arctic", "bm25"]
MAX_TOKENS = 512
SAMPLE = 3000


def load(name: str) -> tuple[list[str], dict[str, set[str]]]:
    """Return the passages, and the passages that answer each question.

    Equal passages are one passage, and equal questions are one question with all their answers.
    """
    if name == "cosqa":
        with urlopen(COSQA + "code_idx_map.txt") as file:
            passages = list(json.load(file))
        with urlopen(COSQA + "cosqa-retrieval-test-500.json") as file:
            pairs = [(row["doc"], row["code"]) for row in json.load(file)]
    elif name == "javascript":
        repository, revision = CODESEARCHNET
        rows = list(load_dataset(repository, name, revision=revision, split="test"))
        rows = sorted(rows, key=lambda row: crc32(row["func_code_url"].encode()))[:SAMPLE]
        passages = [row["func_code_string"] for row in rows]
        pairs = [
            (first_paragraph(row["func_documentation_string"]), row["func_code_string"])
            for row in rows
        ]
    else:
        repository, revision = CODEEDITSEARCH
        rows = [
            row
            for row in load_dataset(repository, name, revision=revision, split="train")
            if row["license"] != "unknown"
        ]
        passages = [row["after"] for row in rows]
        pairs = [(row["instruction"].strip(), row["after"]) for row in rows]
    answers: dict[str, set[str]] = defaultdict(set)
    for question, passage in pairs:
        if len(question.split()) >= 3 and question.isascii() and "http" not in question:
            answers[question[:1000]].add(passage)
    return list(dict.fromkeys(passages)), dict(answers)


def first_paragraph(comment: str) -> str:
    """Return the words of a comment before the first empty line or tag such as @param."""
    lines: list[str] = []
    for line in comment.strip().splitlines():
        if not line.strip() or line.strip().startswith("@"):
            break
        lines.append(line.strip())
    return " ".join(lines)


def cut(text: str, embedder: SentenceTransformerEmbedder) -> str:
    """Cut a passage to MAX_TOKENS tokens of the embedder."""
    while (tokens := embedder.count(text)) > MAX_TOKENS:
        text = text[: int(len(text) * 0.95 * MAX_TOKENS / tokens)]
    return text


def prepare(folder: str, copy: str) -> None:
    """Copy a model, set to load on any CPU in 32 bits and without code from its repository."""
    shutil.copytree(folder, copy, dirs_exist_ok=True)
    # Some models are published in 16 bits, which many CPUs compute several times more slowly.
    path = Path(copy, "config.json")
    path.write_text(json.dumps(json.loads(path.read_text()) | {"torch_dtype": "float32"}))
    # CodeRankEmbed passes an argument that its own code accepts, and the class of the same model
    # in transformers refuses.
    path = Path(copy, "sentence_bert_config.json")
    settings = json.loads(path.read_text()) if path.exists() else {}
    if settings.get("model_args", {}).pop("safe_serialization", None) is not None:
        path.write_text(json.dumps(settings))


def fused(
    dataset: str,
    chunks: Sequence[Chunk],
    index: BM25Index,
    answers: dict[str, set[str]],
    cosines: Any,
) -> dict[str, Any]:
    """Measure every way to put the two searches together, in the format of `fusion.py`."""
    holders = Counter(word for _, counts in count_words(chunks, tokenize_code) for word in counts)
    results: dict[tuple[str, float], list[list[float]]] = defaultdict(list)
    spreads = []
    for (question, found), scores in zip(answers.items(), cosines, strict=True):
        best = np.argsort(-scores, kind="stable")[:K]
        dense = [ScoredChunk(chunks[place], float(scores[place])) for place in best]
        spreads.append(dense[0].score - dense[-1].score)
        lexical = index.search(dataset, question, K)
        most = possible(tokenize_code(question), holders, len(chunks))
        for row, hits in fusions(dense, [("", lexical, most)]):
            results[row].append(measure([hit.chunk.text for hit in hits], found))
    return {
        "spread": float(np.median(spreads)),
        # The half on which the settings are chosen.
        "chosen_on": [crc32(question.encode()) % 2 == 0 for question in answers],
        "results": [
            {"option": option, "setting": setting, "values": np.round(values, 4).tolist()}
            for (option, setting), values in results.items()
        ],
    }


def run(dataset: str, model: str, fusion: bool) -> dict[str, Any]:
    """Measure one model, or BM25, on every question of a dataset."""
    passages, answers = load(dataset)
    print(f"{len(passages)} passages, {len(answers)} questions", flush=True)
    part: dict[str, Any] = {
        "dataset": dataset,
        "model": model,
        "passages": len(passages),
        # A question that stands in its answer word for word needs no search by meaning.
        "copied": np.mean([any(q in text for text in found) for q, found in answers.items()]),
    }
    if model == "bm25" or fusion:
        index = BM25Index(tokenizer=tokenize_code)
        chunks = [
            Chunk(
                id=str(place),
                parent_id=str(place),
                doc_id=dataset,
                namespace=dataset,
                text=text,
                kind=BlockKind.PARAGRAPH,
                token_count=0,
            )
            for place, text in enumerate(passages)
        ]
        start = time.perf_counter()
        index.replace(dataset, dataset, chunks)
        part["seconds"] = time.perf_counter() - start
    if model == "bm25":
        rankings = [
            [hit.chunk.text for hit in index.search(dataset, question, K)] for question in answers
        ]
    else:
        repository, revision, query_prefix, _, _ = MODELS[model]
        folder = snapshot_download(
            repository, revision=revision, ignore_patterns=["onnx/*", "openvino/*"]
        )
        with TemporaryDirectory() as copy:
            prepare(folder, copy)
            embedder = SentenceTransformerEmbedder(copy, query_prefix=query_prefix)
        texts = [cut(text, embedder) for text in passages]
        part["dimension"] = embedder.dimension
        part["max_tokens"] = embedder.max_tokens
        part["shortened"] = np.mean([a != b for a, b in zip(texts, passages, strict=True)])
        embedded: list[Any] = []
        start = time.perf_counter()
        for place in range(0, len(texts), 512):
            embedded += embedder.embed_passages(texts[place : place + 512])
            print(f"{len(embedded)} in {time.perf_counter() - start:.0f} s", flush=True)
        part["seconds"] = time.perf_counter() - start
        vectors = normalise(embedded)
        start = time.perf_counter()
        queries = normalise([embedder.embed_query(question) for question in answers])
        part["query_seconds"] = (time.perf_counter() - start) / len(answers)
        if fusion:
            return part | fused(dataset, chunks, index, answers, queries @ vectors.T)
        rankings = [
            [passages[place] for place in np.argsort(-(vectors @ query), kind="stable")[:K]]
            for query in queries
        ]
    # Linux gives KiB.
    part["memory"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    part["cpu"] = next(
        line.split(":")[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    part["values"] = [
        measure(ranking, found) for ranking, found in zip(rankings, answers.values(), strict=True)
    ]
    return part


def table(paths: Sequence[Path]) -> None:
    """Print the results of the parts."""
    parts = sorted(
        (json.loads(path.read_text()) for path in paths),
        key=lambda part: ([*MODELS, "bm25"].index(part["model"]), part["dataset"]),
    )
    values = {(part["dataset"], part["model"]): np.asarray(part["values"]) for part in parts}
    datasets = sorted({part["dataset"] for part in parts})
    models = list(dict.fromkeys(part["model"] for part in parts))
    random = np.random.default_rng(0)
    # The same questions are drawn for every model.
    sizes = {name: len(values[name, models[0]]) for name in datasets}
    draws = {name: random.integers(0, size, (5000, size)) for name, size in sizes.items()}

    def difference(model: str, reference: str, metric: int, names: Sequence[str]) -> str:
        """Return the difference from the reference, with its 95% bootstrap interval."""
        gaps = [(values[name, model] - values[name, reference])[:, metric] for name in names]
        samples = [gap[draws[name]].mean(axis=1) for name, gap in zip(names, gaps, strict=True)]
        low, high = np.percentile(np.mean(samples, axis=0), [2.5, 97.5])
        return f"{np.mean([gap.mean() for gap in gaps]):+.3f} [{low:+.3f}, {high:+.3f}]"

    def head(*columns: str) -> None:
        print(f"| {' | '.join(columns)} |\n| --- |{' ---: |' * (len(columns) - 1)}")

    print("In brackets the 95% bootstrap interval of a difference, over the same questions.\n")
    print("## Datasets\n")
    head("dataset", "passages", "questions", "questions found word for word in the answer")
    for part in parts:
        if part["model"] == models[0]:
            print(
                f"| {part['dataset']} | {part['passages']} | {len(part['values'])} "
                f"| {part['copied']:.1%} |"
            )

    for title, names in [
        ("Mean of the datasets", datasets),
        *((name, [name]) for name in datasets),
    ]:
        print(f"\n## {title}\n")
        gaps = [(metric, ref) for ref in REFERENCES for metric in (1, 3)]
        head("model", *METRICS, *(f"{METRICS[metric]} against {ref}" for metric, ref in gaps))
        for model in models:
            means = np.mean([values[name, model].mean(axis=0) for name in names], axis=0)
            cells = [f"{mean:.3f}" for mean in means]
            cells += ["" if model == r else difference(model, r, m, names) for m, r in gaps]
            print(f"| {model} | {' | '.join(cells)} |")

    print("\n## Mean nDCG@10 of the row less that of the column\n")
    head("model", *models)
    for row in models:
        cells = ["" if row == column else difference(row, column, 3, datasets) for column in models]
        print(f"| {row} | {' | '.join(cells)} |")

    print("\n## Models\n")
    head("model", "name", "revision", "million parameters", "dimension", "longest text", "licence")
    for model in models:
        if model in MODELS:
            name, revision, _, size, licence = MODELS[model]
            part = next(part for part in parts if part["model"] == model)
            print(
                f"| {model} | {name} | {revision[:7]} | {size} | {part['dimension']} "
                f"| {part['max_tokens']} | {licence} |"
            )

    print("\n## Cost\n")
    head("model", "dataset", "passages/s", "ms for a question", "peak GiB", "shortened", "CPU")
    for part in parts:
        query = f"{part['query_seconds'] * 1000:.0f}" if "query_seconds" in part else ""
        shortened = f"{part['shortened']:.1%}" if "shortened" in part else ""
        print(
            f"| {part['model']} | {part['dataset']} | {part['passages'] / part['seconds']:.1f} "
            f"| {query} | {part['memory']:.1f} | {shortened} | {part['cpu']} |"
        )
    print("\nThe memory is that of the whole process, with the libraries and the dataset.")
    print("The parts run on different processors, so small differences in speed mean nothing.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--model", choices=[*MODELS, "bm25"])
    parser.add_argument("--fusion", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--table", type=Path, nargs="+")
    arguments = parser.parse_args()
    check()
    assert first_paragraph("Add two\nnumbers.\n@param a") == "Add two numbers."
    if arguments.table:
        table(arguments.table)
    elif arguments.dataset and arguments.model and arguments.out:
        part = run(arguments.dataset, arguments.model, arguments.fusion)
        arguments.out.write_text(json.dumps(part))
    else:
        parser.error("give --dataset, --model and --out, or --table")
