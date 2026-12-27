# Architecture overview

This page is a one-page map of the repository. The full design is in [`docs/specs/2026-10-16-agentic-rag-design.md`](specs/2026-10-16-agentic-rag-design.md), and the decisions are recorded in [`docs/adr/`](adr/README.md).

## Packages

| Path | Distribution | Import | Role |
|---|---|---|---|
| `packages/engine` | `agentic-rag` | `agentic_rag` | Domain-agnostic RAG engine: types, ports, pipelines, evidence pack, evaluation, adapters |
| `packages/code-rag` | `agentic-rag-code` | `agentic_rag_code` | AST-aware code retrieval for Python and TypeScript, built on the engine's ports |
| `services/qvac-worker` | none (Node 22) | none | Runs the models of the `qvac` adapter with the QVAC SDK (ADR-0013) |
| `research/` | none | none | Benchmark runners, dataset builders, experiments and the technical report |

## Engine layers

Each layer may import only the layers below it. import-linter enforces this in CI.

```
agentic_rag.testing                        conformance suites for adapters (`testing` extra)
agentic_rag.adapters                       backends behind optional extras (qvac, local, vector, lexical, sql, cache, memory)
agentic_rag.ingest | retrieval | generation | agent | eval
agentic_rag.evidence                       EvidencePack construction
agentic_rag.ports                          typing.Protocol interfaces
agentic_rag.types                          domain-neutral data model
```

`agentic_rag` never imports `agentic_rag_code`. The dependency only goes the other way.

## Data flow

**Ingestion**

The application runs one ingestion of a document at a time, and does not delete the document meanwhile, for example with one queue or one lock for each document. The engine takes no lock, because its stores can be shared by several processes. Two versions of one document written together can mix: a chunk of one then has a parent of the other. When that parent does not contain the chunk, `HybridRetriever` shows the chunk alone, with a warning that names the document. Ingesting the document again, alone, repairs it. Different documents can be ingested at the same time.

```
file -> Parser -> Document(blocks) -> Cleaner -> Chunker -> (parents, children)
     -> ParentStore.replace(parents)
     -> Embedder.embed_passages(children) -> VectorStore.replace
     -> LexicalIndex.replace(children)
     -> IngestResult(stats, section_tree, warnings)
```

The parsers refuse a file over the limits of `ParsingConfig`: the unpacked size and the number of parts of an Office file, and the number of pages or slides. The application passes the config to each parser, and checks the size of the uploaded file itself.

These limits are checked before the parsing, and do not bound its time and memory. An application that reads files from other people can wrap a parser in `ProcessParser` (ADR-0011), which parses each file in a new process and ends it at a limit:

```python
registry.register(".pdf", ProcessParser(PdfParser(config), timeout_seconds=..., max_memory_mb=...))
```

- **Threads.** PyMuPDF does not support several threads. Without the wrapper, an application parses one PDF at a time, with a lock or a single worker thread. With it, several threads can parse at once.
- **Limits.** The engine has no default for them, so measure your own files. The time includes the start of the process, about a second for each file. The memory works only on Linux, and is an error on other systems. It counts the address space, and most of that is the libraries: in CI, a PDF with 20 pages of text needs 1000 MB. Over a limit, `parse` raises `UnreadableDocument`. For the memory, the message is often the parser's own, that the file is damaged, because PyMuPDF does not say that it got no memory. It can also stop answering, and then the limit of time ends it.
- **Main script.** The script that starts the application needs the `if __name__ == "__main__"` guard, because the new process imports it again. The parser has to be picklable.
- **No sandbox.** The process has the user, the files and the network of the application. Only its time and memory are limited.

**Query**

```
query -> QueryTransform* -> {VectorStore.search, LexicalIndex.search} -> Fusion
      -> Reranker -> MMR -> ParentStore expansion -> EvidencePackBuilder
      -> (optional) LLM with strict citation policy -> Answer(evidence, citations)
```

The `warnings` of a result are for the logs of the application. They quote the errors of the backends, which can name hosts and files, so an end user should get a message written by the application. The passages come from the documents: an application that renders them as Markdown or HTML has to sanitise them, like any text it did not write.

A `Task` (`agentic_rag.agent.tasks`) says which prompt to use, what to search and whether the answer must cite. `run_task` runs any of them. When a task searches twice, each search gets half of the token budget.

With an `AnswerCache`, `run_task` gives a stored answer back with its evidence. The key holds the question, every setting of the task and the retriever, and `setup`, where the application names what the engine cannot read, such as the models. Change `setup` when one of those changes.

## Ports

The ports are:

- `Embedder`
- `VectorStore`
- `LexicalIndex`
- `ParentStore`
- `Reranker`
- `LLM`
- `Cache`
- `TokenCounter`

Their exact signatures are fixed by ADR-0005 (milestone M1). Every port has an in-memory version in `agentic_rag.adapters.memory`, for tests, examples and the search by words of `arag-code`, and a conformance suite that every adapter must pass.

## Tracks

- **Foundation (M0–M2):** workspace, contracts and the evaluation harness.
- **Engine (E1–E6):** extract ingestion, retrieval, adapters and the agent runtime from BitPolito Academy, release the engine, then migrate Academy onto it.
- **Research (R1–R5):** code ingestion, code retrieval, the benchmark dataset, the agent and its Task Completion Rate harness, and the technical report.
