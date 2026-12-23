# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "agentic-rag[cross-encoder]",
#     "bm25s==0.3.17",
#     "datasets==5.2.0",
#     "numpy>=2",
#     "sentence-transformers==6.3.0",
#     "torch==2.16.0",
# ]
#
# [tool.uv.sources]
# agentic-rag = { path = "../../packages/engine", editable = true }
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Compare ways to fuse the dense and the lexical search, for issue 163.

Run one part, which downloads its dataset and its model, or print the tables of the parts:

    uv run research/benchmark/fusion.py --dataset scifact --model arctic --out part.json
    uv run research/benchmark/fusion.py --table part.json ...

The index, the embedder and `fuse` are those of the engine. The dense search is exact, in NumPy.
Reranking and MMR are not measured. Each option has one setting, chosen for all the parts on half
of the questions. The tables show the other half.

Datasets:

- scifact: scientific claims and abstracts. Claims CC BY 4.0, abstracts ODC-By 1.0.
  Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020.
- programmers: titles of Stack Exchange questions and their duplicates. Published as Apache-2.0,
  the posts are CC BY-SA. Hoogeveen et al., "CQADupStack", ADCS 2015.
- wikipedia-en, wikipedia-it: passages and questions written by a model. CC BY-SA 3.0.
  ellamind, "wikipedia-2023-11-retrieval-multilingual-queries".
- belebele-en, belebele-it: passages and questions written by people, the same in both languages.
  CC BY-SA 4.0. Bandarkar et al., "The Belebele Benchmark", ACL 2024.

The first three come in the format of MTEB (Muennighoff et al., EACL 2023).
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any
from zlib import crc32

import numpy as np
from agentic_rag.adapters.lexical.bm25 import K1, BM25Index, count_words
from agentic_rag.adapters.lexical.tokenizer import tokenize
from agentic_rag.adapters.local.embedder import SentenceTransformerEmbedder
from agentic_rag.config import RetrievalConfig
from agentic_rag.retrieval.fusion import fuse
from agentic_rag.types import BlockKind, Chunk, ScoredChunk
from bm25s.stopwords import STOPWORDS_EN_PLUS, STOPWORDS_ITALIAN
from datasets import load_dataset
from huggingface_hub import snapshot_download

SCIFACT = ("mteb/scifact", "cf10ab6856b15b0e670ef8ae5dae4e266c12d035")
PROGRAMMERS = ("mteb/cqadupstack-programmers", "339629ee116f204b54b1cfd50b9084199a6d415c")
WIKIPEDIA = ("mteb/WikipediaRetrievalMultilingual", "757426bd952ed691a381c46719bf78cd149041e7")
BELEBELE = ("facebook/belebele", "c8e56b6fb6e58e7000e648ffb8828375ac7c059b")
DATASETS = [
    "scifact",
    "programmers",
    "wikipedia-en",
    "belebele-en",
    "wikipedia-it",
    "belebele-it",
]
# Name, revision, prefix of a query and of a passage. None uses what the model publishes.
MODELS = {
    "arctic": (
        "Snowflake/snowflake-arctic-embed-xs",
        "d8c86521100d3556476a063fc2342036d45c106f",
        None,
        None,
    ),
    "e5": (
        "intfloat/multilingual-e5-small",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        "query: ",
        "passage: ",
    ),
    "granite": (
        "ibm-granite/granite-embedding-107m-multilingual",
        "d6cffd338414d6a1c1f5decfad5fec62eebc90d5",
        None,
        None,
    ),
}

K = RetrievalConfig().retrieve_k
WEIGHTS = [weight / 10 for weight in range(1, 10)]  # of the lexical search
RRF_K = [1, 5, 10, 20, 60]
METRICS = ["recall@5", "recall@20", "MRR@10", "nDCG@10"]
PRESENT = "present formula"
DEFAULTS = {PRESENT: RetrievalConfig().lexical_weight, "rrf": RetrievalConfig().rrf_k}
# The language of a document is not known to the index, so both lists are always used.
COMMON = {*STOPWORDS_EN_PLUS, *STOPWORDS_ITALIAN}

Hits = list[ScoredChunk]
Row = tuple[str, float]  # an option and its setting


def load(name: str) -> tuple[dict[str, str], dict[str, str], dict[str, set[str]]]:
    """Return the passages, the questions and the passages that answer each question."""
    if name.startswith("belebele"):
        language = {"en": "eng_Latn", "it": "ita_Latn"}[name[-2:]]
        rows = load_dataset(BELEBELE[0], language, revision=BELEBELE[1], split="test")
        texts = dict.fromkeys(row["flores_passage"] for row in rows)
        passages = {str(number): text for number, text in enumerate(texts)}
        ids = {text: key for key, text in passages.items()}
        questions = {str(number): row["question"] for number, row in enumerate(rows)}
        answers = {str(number): {ids[row["flores_passage"]]} for number, row in enumerate(rows)}
        return passages, questions, answers

    if name.startswith("wikipedia"):
        repository, revision = WIKIPEDIA
        configs = [f"{name[-2:]}-{part}" for part in ("corpus", "queries", "qrels")]
    else:
        repository, revision = {"scifact": SCIFACT, "programmers": PROGRAMMERS}[name]
        configs = ["corpus", "queries", "default"]
    corpus, queries, judgements = (
        [
            row
            for split in load_dataset(repository, config, revision=revision).values()
            for row in split
        ]
        for config in configs
    )
    passages = {row["_id"]: f"{row['title']}\n{row['text']}".strip() for row in corpus}
    passages = {key: text for key, text in passages.items() if text}
    found: dict[str, set[str]] = defaultdict(set)
    for row in judgements:
        if row["score"] > 0:
            found[row["query-id"]].add(row["corpus-id"])
    questions = {row["_id"]: row["text"] for row in queries if row["_id"] in found}
    return passages, questions, dict(found)


def shorten(text: str, embedder: SentenceTransformerEmbedder) -> str:
    """Cut a passage to what the embedder accepts. The lexical search reads the same text."""
    while (tokens := embedder.count(text)) > embedder.max_tokens:
        text = text[: int(len(text) * 0.95 * embedder.max_tokens / tokens)]
    return text


def scale(hits: Hits) -> Hits:
    """Spread the scores of one search from 0 to 1."""
    low, high = hits[-1].score, hits[0].score
    if low == high:
        return hits
    return [ScoredChunk(hit.chunk, (hit.score - low) / (high - low)) for hit in hits]


def rankings(
    dense: Hits, searches: Sequence[tuple[str, Hits, float]]
) -> Iterator[tuple[Row, Hits]]:
    """Yield the ranking of every option with every setting.

    Each lexical search comes with a suffix for the names and the best score a passage could have.
    """
    yield ("dense only", 0), dense
    for suffix, lexical, possible in searches:
        yield (f"lexical only{suffix}", 0), lexical
        for rrf_k in RRF_K:
            config = RetrievalConfig(fusion="rrf", rrf_k=rrf_k)
            yield (f"rrf{suffix}", rrf_k), fuse(dense, lexical, config)
        reached = lexical[0].score / possible if lexical else 0.0
        for name, hits, share in (
            (PRESENT, dense, 1.0),
            ("dense scaled", scale(dense), 1.0),
            # `fuse` makes the best lexical score 1, so the weight brings it back to its share.
            ("lexical by possible score", dense, reached),
            ("dense scaled, lexical by possible score", scale(dense), reached),
        ):
            for weight in WEIGHTS:
                total = 1 - weight + weight * share
                config = RetrievalConfig(
                    dense_weight=(1 - weight) / total, lexical_weight=weight * share / total
                )
                yield (name + suffix, weight), fuse(hits, lexical, config)


def measure(ranking: Sequence[str], answers: set[str]) -> list[float]:
    """Return the values of METRICS for one question."""
    places = [place for place, key in enumerate(ranking, start=1) if key in answers]
    gain = sum(1 / math.log2(place + 1) for place in places if place <= 10)
    ideal = sum(1 / math.log2(place + 1) for place in range(1, min(len(answers), 10) + 1))
    return [
        sum(place <= 5 for place in places) / len(answers),
        sum(place <= 20 for place in places) / len(answers),
        1 / places[0] if places and places[0] <= 10 else 0.0,
        gain / ideal,
    ]


def run(dataset: str, model: str) -> dict[str, Any]:
    """Measure every option on every question of a dataset."""
    repository, revision, query_prefix, passage_prefix = MODELS[model]
    embedder = SentenceTransformerEmbedder(
        snapshot_download(repository, revision=revision, ignore_patterns=["onnx/*", "openvino/*"]),
        query_prefix=query_prefix,
        passage_prefix=passage_prefix,
    )
    passages, questions, answers = load(dataset)
    chunks = [
        Chunk(
            id=key,
            parent_id=key,
            doc_id=dataset,
            namespace=dataset,
            text=shorten(text, embedder),
            kind=BlockKind.PARAGRAPH,
            token_count=0,
        )
        for key, text in passages.items()
    ]
    print(f"{len(chunks)} passages, {len(questions)} questions", flush=True)
    texts = [chunk.text for chunk in chunks]
    vectors = normalise(
        [
            vector
            for start in range(0, len(texts), 512)
            for vector in embedder.embed_passages(texts[start : start + 512])
        ]
    )
    print("embedded", flush=True)

    indexes: list[tuple[str, Callable[[str], list[str]], BM25Index, Counter[str]]] = []
    for suffix, tokenizer in (("", tokenize), (", no common words", without_common_words)):
        index = BM25Index(tokenizer=tokenizer)
        index.replace(dataset, dataset, chunks)
        holders = Counter(word for _, counts in count_words(chunks, tokenizer) for word in counts)
        indexes.append((suffix, tokenizer, index, holders))

    results: dict[Row, list[list[float]]] = defaultdict(list)
    spreads = []
    for key, question in questions.items():
        scores = vectors @ normalise([embedder.embed_query(question)])[0]
        best = np.argsort(-scores, kind="stable")[:K]
        dense = [ScoredChunk(chunks[place], float(scores[place])) for place in best]
        spreads.append(dense[0].score - dense[-1].score)
        searches = [
            (
                suffix,
                index.search(dataset, question, K),
                possible(tokenizer(question), holders, len(chunks)),
            )
            for suffix, tokenizer, index, holders in indexes
        ]
        for row, hits in rankings(dense, searches):
            results[row].append(measure([hit.chunk.id for hit in hits], answers[key]))
    return {
        "dataset": dataset,
        "model": model,
        "passages": len(chunks),
        "spread": float(np.median(spreads)),
        # The half on which the settings are chosen.
        "chosen_on": [crc32(key.encode()) % 2 == 0 for key in questions],
        "results": [
            {"option": option, "setting": setting, "values": np.round(values, 4).tolist()}
            for (option, setting), values in results.items()
        ],
    }


def normalise(vectors: Sequence[Sequence[float]]) -> Any:
    """Return the vectors as a matrix, each with length 1."""
    matrix = np.asarray(vectors, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def without_common_words(text: str) -> list[str]:
    """Split a text as the engine does, and drop the common words of English and Italian."""
    return [word for word in tokenize(text) if word not in COMMON]


def possible(words: Sequence[str], holders: Counter[str], passages: int) -> float:
    """Return the score that BM25 approaches when a passage repeats every word of the question."""
    return sum(
        (K1 + 1) * math.log(1 + (passages - holders[word] + 0.5) / (holders[word] + 0.5))
        for word in set(words)
    )


def table(paths: Sequence[Path]) -> None:
    """Choose the settings on one half of the questions and print the results on the other."""
    parts = [json.loads(path.read_text()) for path in paths]
    values: dict[tuple[str, str], dict[Row, Any]] = {}
    for part in parts:
        values[part["dataset"], part["model"]] = {
            (row["option"], row["setting"]): np.asarray(row["values"]) for row in part["results"]
        }
    chosen_on = {part["dataset"]: np.asarray(part["chosen_on"]) for part in parts}
    rows = list(next(iter(values.values())))
    options = list(dict.fromkeys(option for option, _ in rows))

    def choose(cells: Sequence[tuple[str, str]]) -> dict[str, Row]:
        def quality(row: Row) -> float:
            return float(np.mean([values[c][row][chosen_on[c[0]], 3].mean() for c in cells]))

        return {option: max((r for r in rows if r[0] == option), key=quality) for option in options}

    present: Row = (PRESENT, DEFAULTS[PRESENT])
    chosen = choose(list(values))
    shown = list(dict.fromkeys([present, ("rrf", DEFAULTS["rrf"]), *chosen.values()]))
    shown += [
        (option, present[1])
        for option in options
        if (option, present[1]) in rows and (option, present[1]) not in shown
    ]
    random = np.random.default_rng(0)
    datasets = list(chosen_on)
    # The same questions are drawn for every option and every model.
    draws = {
        name: random.integers(0, (~half).sum(), (5000, (~half).sum()))
        for name, half in chosen_on.items()
    }

    def difference(row: Row, names: Sequence[str], metric: int) -> str:
        """Return the difference from the present formula, with its 95% bootstrap interval."""
        means, samples = [], []
        for name in names:
            gaps = np.mean(
                [
                    (cell[row] - cell[present])[~chosen_on[name], metric]
                    for (dataset, _), cell in values.items()
                    if dataset == name
                ],
                axis=0,
            )
            means.append(gaps.mean())
            samples.append(gaps[draws[name]].mean(axis=1))
        low, high = np.percentile(np.mean(samples, axis=0), [2.5, 97.5])
        return f"{np.mean(means):+.3f} [{low:+.3f}, {high:+.3f}]"

    print("## Parts\n\n| dataset | model | passages | questions reported | median cosine spread |")
    print("| --- | --- | ---: | ---: | ---: |")
    for part in parts:
        reported = (~chosen_on[part["dataset"]]).sum()
        print(
            f"| {part['dataset']} | {part['model']} | {part['passages']} | {reported} "
            f"| {part['spread']:.3f} |"
        )
    print("\nThe spread is the first cosine less the 20th, in the search of one question.")

    print("\n## Mean of the datasets\n")
    print("The setting is the lexical weight, or `rrf_k`. In brackets the 95% interval of the")
    print("difference from the present formula.\n")
    print(
        f"| option | setting | {' | '.join(METRICS)} | recall@20 difference | nDCG@10 difference |"
    )
    print("| --- | ---: |" + " ---: |" * (len(METRICS) + 2))
    for row in shown:
        means = np.mean(
            [cell[row][~chosen_on[name]].mean(axis=0) for (name, _), cell in values.items()], axis=0
        )
        numbers = " | ".join(f"{mean:.3f}" for mean in means)
        mark = (
            " (chosen)"
            if chosen[row[0]] == row and len([r for r in rows if r[0] == row[0]]) > 1
            else ""
        )
        print(
            f"| {row[0]} | {row[1]:g}{mark} | {numbers} "
            f"| {difference(row, datasets, 1)} | {difference(row, datasets, 3)} |"
        )

    for metric in (3, 1):
        print(f"\n## Difference of {METRICS[metric]} for each dataset\n")
        print(f"| option | setting | {' | '.join(datasets)} |")
        print("| --- | ---: |" + " ---: |" * len(datasets))
        for row in shown[1:]:
            cells = " | ".join(difference(row, [name], metric) for name in datasets)
            print(f"| {row[0]} | {row[1]:g} | {cells} |")

    print("\n## nDCG@10 of each part\n")
    print(f"| option | setting | {' | '.join(f'{name} {model}' for name, model in values)} |")
    print("| --- | ---: |" + " ---: |" * len(values))
    for row in shown:
        cells = " | ".join(
            f"{cell[row][~chosen_on[name], 3].mean():.3f}" for (name, _), cell in values.items()
        )
        print(f"| {row[0]} | {row[1]:g} | {cells} |")

    print("\n## The setting that each part alone would choose\n")
    print(f"| option | {' | '.join(f'{name} {model}' for name, model in values)} |")
    print("| --- |" + " ---: |" * len(values))
    alone = [choose([cell]) for cell in values]
    for option in options:
        if chosen[option][1]:
            print(f"| {option} | {' | '.join(f'{best[option][1]:g}' for best in alone)} |")


def check() -> None:
    """Compare the metrics with values worked out by hand."""
    assert measure(["a", "x", "b"], {"a", "b"}) == [1, 1, 1, 1.5 / (1 + 1 / math.log2(3))]
    assert measure(["x"] * 5 + ["a"], {"a"}) == [0, 1, 1 / 6, 1 / math.log2(7)]
    assert measure(["x"], {"a"}) == [0, 0, 0, 0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--table", type=Path, nargs="+")
    arguments = parser.parse_args()
    check()
    if arguments.table:
        table(arguments.table)
    elif arguments.dataset and arguments.model and arguments.out:
        arguments.out.write_text(json.dumps(run(arguments.dataset, arguments.model)))
    else:
        parser.error("give --dataset, --model and --out, or --table")
