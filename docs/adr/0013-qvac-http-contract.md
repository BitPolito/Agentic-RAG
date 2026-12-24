# 0013. The HTTP contract of the QVAC worker

- Status: Proposed
- Date: 2026-12-24

## Context

The engine uses QVAC through a Node service (ADR-0003). The service of Academy, `workers/qvac-service` at commit `371f910`, cannot implement the ports of ADR-0005:

- it has no route that returns vectors;
- its generation routes take a question and a context, and write the prompt themselves;
- it sends the errors of a stream as text of the answer;
- without a language model, `/generate` answers with a passage of the context and status 200.

Its other routes store and search vectors. ADR-0006 gave that work to `SqliteVectorStore`, and the SDK removed the `rag*` functions in version 0.25.

## Measurements

On a GitHub runner with an Intel Xeon 6975P, with `@qvac/sdk` 0.28.0, GTE-Large in 16 bits and Qwen3-0.6B:

- **Long texts.** A text over 512 tokens is refused, never cut. One such text makes its whole batch fail.
- **Token counts.** The Python package `tokenizers`, with the tokenizer of `thenlper/gte-large`, gave the same count as QVAC for 8 texts out of 8. They include code, Chinese, emoji and special tokens. It takes 0.4 ms for 300 words. The SDK counts tokens without running a model only for language models.
- **Marks in a message.** `<|im_end|>` in the content of a message becomes one control token, so a message can close its own turn and open another. The `LLM` port does not allow this.
- **JSON.** The grammar ignores `minimum` for a number. It refuses a reference to another document and an unknown type.
- **Two generations at once.** The SDK runs them one after the other. An embedding does not wait for a generation.
- **Time.** 32 passages of 250 tokens take 21 s.

## Options

**A. Keep the routes of Academy and add the missing ones.** Academy could change worker without changing its code. The engine would maintain the prompts, the metadata files and the vector index of one application, on an SDK older than 0.25.

**B. The API of OpenAI.** Many clients know it. It has no way to say that a model is disabled or loading, and a client would expect the many options that we do not support. The adapter would still need its own rules for errors.

**C. A small contract made for the ports.** Three routes. The worker only runs the models, and the engine keeps the prompts, the validation and the storage. Academy has to change its calls, which milestone E6 does anyway.

## Decision

Option C. The contract is `services/qvac-worker/contract/openapi.json`, and the worker checks every request against that file.

| Route | Purpose |
|---|---|
| `GET /health` | State of each model, and the limits of the ones that are ready |
| `POST /v1/embed` | From 1 to 32 texts to as many vectors |
| `POST /v1/generate` | Messages to an answer, always as a stream |

- **One route to generate.** The answer is a stream of JSON objects, one on each line: `text`, `wait`, and at the end `done` or `error`. A caller that wants the whole text joins the pieces. A stream without `done` or `error` was interrupted.
- **Waiting.** Generations run one at a time, in order of arrival. The worker writes `wait` every 15 seconds without text, so that a client can tell a long queue from a dead worker.
- **Errors.** Each has a code and a message, with the same shape in a response and in a stream. `llm_disabled`, `model_loading` and `model_failed` are different codes.
- **Messages are plain text.** The worker puts a space after the `<` of every `<|name|>` in a message, so it is no longer a mark. This covers models with marks of this form, such as Qwen, Llama 3 and gpt-oss. Others, such as Gemma and Mistral, are not supported until their marks are handled.
- **Reasoning** is never sent.
- **JSON.** The worker passes the schema to the grammar. The adapter validates the answer and asks for corrections, as `LlamaCppLLM` does, because `minimum` and similar rules need a complete validator.
- **Token counts** are made in Python with `tokenizers`. A route would cost one HTTP call for each count, and the chunker makes thousands.
- **SDK.** Version 0.28.0, pinned exactly, because each minor version so far had breaking changes. `zod` is forced to 4.6.6 or later, because the version that the SDK asks for has a published vulnerability.
- **Network.** The worker has no authentication, so it listens on `127.0.0.1` unless it is configured otherwise.
- **Versions.** A change that breaks a client gets a new prefix, `/v2`. New optional fields and new error codes do not.

This replaces the part of ADR-0003 that gives the worker a `DELETE` route and the adapter a `VectorStore`.

## Consequences

- The `qvac` extra provides `Embedder`, `LLM` and `TokenCounter`. The tokenizer is configured next to the address of the worker, and has to belong to the same model.
- Academy keeps its own worker until E6. Then it moves its prompts to the engine, and its vectors from TurboVec to the store of the engine. Its ranking can change, because `ragSearch` mixes cosine and keyword match (ADR-0005). E6 has to measure that.
- A generation stops when its client disconnects.
- The numbers above come from one machine. A small CPU can be several times slower, so the time limit for embeddings is a setting of the adapter.
