# Benchmark

This directory holds the benchmark runners and metrics:

- retrieval metrics: Recall@K, Precision@K, MRR and nDCG;
- the agent metric, Task Completion Rate;
- system metrics: latency and VRAM per stage.

`vector_stores.py` compares the vector stores of ADR-0006. It takes about 45 minutes. In CI each part ran on a machine with 4 threads and 16 GB of memory:

```bash
uv run research/benchmark/vector_stores.py
```
