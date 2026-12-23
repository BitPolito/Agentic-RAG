# Architecture overview

This page is a one-page map of the repository. The full design is in [`docs/specs/2026-10-16-agentic-rag-design.md`](specs/2026-10-16-agentic-rag-design.md), and the decisions are recorded in [`docs/adr/`](adr/README.md).

## Packages

| Path | Distribution | Import | Role |
|---|---|---|---|
| `packages/engine` | `agentic-rag` | `agentic_rag` | Domain-agnostic RAG engine: types, ports, pipelines, evidence pack, evaluation, adapters |
| `packages/code-rag` | `agentic-rag-code` | `agentic_rag_code` | AST-aware code retrieval for Python and TypeScript, built on the engine's ports |
| `services/qvac-worker` | none (Node 22) | none | QVAC SDK service used by the `qvac` adapter (ported in milestone E3) |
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

Their exact signatures are fixed by ADR-0005 (milestone M1). Every port has an in-memory fake in `agentic_rag.adapters.memory`, and a conformance suite that every adapter must pass.

## Tracks

- **Foundation (M0–M2):** workspace, contracts and the evaluation harness.
- **Engine (E1–E6):** extract ingestion, retrieval, adapters and the agent runtime from BitPolito Academy, release the engine, then migrate Academy onto it.
- **Research (R1–R5):** code ingestion, code retrieval, the benchmark dataset, the agent and its Task Completion Rate harness, and the technical report.
