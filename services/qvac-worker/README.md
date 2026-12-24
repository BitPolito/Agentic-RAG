# QVAC worker

A local HTTP service that runs an embedding model and a language model with the [QVAC SDK](https://github.com/tetherto/qvac). The `qvac` adapter of `agentic-rag` calls it. It does not store or search anything, and writes no prompt of its own.

- **Contract:** [`contract/openapi.json`](contract/openapi.json). The reasons are in [ADR-0013](../../docs/adr/0013-qvac-http-contract.md).
- **Origin:** ported from `workers/qvac-service` of BitPolito Academy, without its routes for ingestion and search.

## Run it

It needs Node 22 or later. On Linux it also needs `libvulkan1` and `libatomic1`. The dependencies take about 2 GB on disk.

```bash
npm ci
npm start
```

The first start downloads the models: about 670 MB for the embeddings and 2.5 GB for the language model. Meanwhile `GET /health` answers 503 and says which model is still loading.

| Variable | Default | Meaning |
|---|---|---|
| `QVAC_HOST` | `127.0.0.1` | Address to listen on. There is no authentication, so anyone who can reach another address can use the models. |
| `QVAC_PORT` | `3001` | Port |
| `QVAC_EMBEDDING_MODEL` | GTE-Large in 16 bits | Path or HTTPS address of a GGUF file |
| `QVAC_LLM_MODEL` | Qwen3-4B in 4 bits | Path or HTTPS address of a GGUF file. Its marks must have the form `<\|name\|>`. |
| `QVAC_LLM_ENABLED` | `true` | `false` runs only the embeddings |
| `QVAC_LLM_CONTEXT` | `8192` | Room for the messages, the reasoning and the answer, in tokens |
| `QVAC_STALL_SECONDS` | `600` | How long a model may be silent before its request fails and the worker restarts the runtime. It has to cover the reading of the longest prompt. |

## Use it from the engine

Install `agentic-rag[qvac]`. The tokenizer must be the one of the embedding model.

```python
from agentic_rag.adapters.qvac.embedder import QvacEmbedder
from agentic_rag.adapters.qvac.llm import QvacLLM

embedder = QvacEmbedder("http://127.0.0.1:3001", "thenlper/gte-large")  # also the TokenCounter
llm = QvacLLM("http://127.0.0.1:3001")
```

## Test it

```bash
npm test
```

The tests replace the SDK. With `QVAC_EMBEDDING_MODEL` and `QVAC_LLM_MODEL` set to two GGUF files, they also start the worker with these models, as CI does.
