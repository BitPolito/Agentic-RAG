# Benchmark

This directory holds the benchmark runners and metrics:

- retrieval metrics: Recall@K, Precision@K, MRR and nDCG;
- the agent metric, Task Completion Rate;
- system metrics: latency and VRAM per stage.

`vector_stores.py` compares the vector stores of ADR-0006. It takes about 45 minutes. In CI each part ran on a machine with 4 threads and 16 GB of memory:

```bash
uv run research/benchmark/vector_stores.py
```

`fusion.py` compares ways to fuse the dense and the lexical search, for issue #163. Each part is one dataset and one embedding model, which it downloads. The workflow `fusion.yml` runs all the parts and prints the tables. One part, and the tables of the parts you have:

```bash
uv run research/benchmark/fusion.py --dataset scifact --model arctic --out scifact-arctic.json
uv run research/benchmark/fusion.py --table *.json
```

`code_embeddings.py` compares embedding models, and BM25, on finding code from a question in plain words, for issue #170. The workflow `code-embeddings.yml` runs all the parts and prints the tables. One part needs Linux, because it reads the name of the processor from `/proc`:

```bash
uv run research/benchmark/code_embeddings.py --dataset cosqa --model arctic --out cosqa-arctic.json
uv run research/benchmark/code_embeddings.py --table *.json
```

With `--fusion` it measures a model and BM25 together, in the ways of `fusion.py`, for issue #183:

```bash
uv run research/benchmark/code_embeddings.py --dataset cosqa --model gte --fusion --out cosqa.json
uv run research/benchmark/fusion.py --table *.json
```
