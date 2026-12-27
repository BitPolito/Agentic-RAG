# 0003. QVAC as an optional adapter, not the engine runtime

- Status: Accepted
- Date: 2026-10-16
- Changed by: [ADR-0013](0013-qvac-http-contract.md), which takes the vector store out of the worker and of its adapter. The text below includes this change

## Context

In Academy, the QVAC SDK (Node 22, llama.cpp, HyperDB) provides embeddings (GTE-Large), dense indexing and LLM inference (Qwen3-4B) behind an HTTP service. Its limits for this project:

- Embedding models cannot be chosen from Python.
- The service does not use the GPU.
- It lacks index deletion.
- It has had runtime stability issues: native runtime crashes, and long model downloads in CI.

The AST research needs code-specific embeddings and GPU-local models on an RTX 5080. Academy has to keep working on QVAC.

## Decision

- QVAC is one adapter set, `agentic_rag.adapters.qvac` behind the `[qvac]` extra. It implements `Embedder`, `LLM` and `TokenCounter` over the documented HTTP contract.
- The Node worker is ported to `services/qvac-worker`. It gets a versioned contract under `services/qvac-worker/contract/`.
- A `local` adapter set is the default for research: sentence-transformers embeddings, a llama.cpp LLM on the GPU, and the vector store of [ADR-0006](0006-vector-store.md).
- The tests of the engine do not need QVAC, because they use in-memory fakes. A separate CI job tests the worker, and the adapter on the real worker with small models. A pull request needs that job too.

## Consequences

- Academy can keep QVAC for its models when it adopts the engine. Its ranking can change, because its vectors move to the store of the engine (ADR-0013), and E6 has to measure that.
- Research is not limited by what the QVAC SDK supports.
- Two backend stacks have to be kept at parity. The eval suite has to pass on both (exit criterion of E3).
