# Changelog

This file lists the changes that matter to an application that uses `agentic-rag` or `agentic-rag-code`. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). [docs/releasing.md](docs/releasing.md) says how a version is made.

## [Unreleased]

Nothing is released yet. This is what works on `main` today.

### Added

**`agentic-rag`**

- Ingestion of PDF, DOCX and PPTX files: parsing with limits on size and pages, cleaning, parent and child chunks, and a section tree (`IngestPipeline`, extras `pdf` and `office`).
- Sentences can start with an accented capital, such as `È`, or an opening quote, `“` or `«`. Before 2026-12-27 they were joined to the one before, so ingest again the documents that have many of them, such as those in Italian: their chunks change.
- `ProcessParser` parses each file in its own process, with a limit of time and, on Linux, one of memory.
- Retrieval by meaning and by words, with fusion, reranking, a choice of chunks that differ, and expansion to the parent (`HybridRetriever`). It goes on with a warning when a part is unavailable, or when a chunk and its parent are from different versions of a document.
- The keyword search finds Chinese and Japanese words inside a sentence.
- Optional steps around the search: `Hyde` and `Rewrite` change the question, and `Compressor` shortens the evidence.
- `EvidencePack` version 1: passages within a token budget, each with an anchor to its source. In the text for the model only the engine writes `[ref_N]`: one that a document contains becomes `[ref N]`.
- Answers with citations that are checked against the evidence, tasks described as data (`Task`, `run_task`), prompts with a version (`PromptRegistry`), and a queue for a model that answers one request at a time (`QueuedLLM`).
- A cache of answers that notices when the documents, the settings or the version of the engine change (`AnswerCache`).
- Ports for every backend, a conformance suite for those who write an adapter (extra `testing`), and in-memory versions for tests. Since 2026-12-27 `InMemoryLexicalIndex` is `BM25Index`: it also finds the parts of a name such as `OP_RETURN`, so tests that use it can get other results.
- Adapters:

  | Port | Adapter | Extra |
  |---|---|---|
  | `VectorStore` | `SqliteVectorStore`, a SQLite file with exact search in memory | `vector` |
  | `LexicalIndex` | `BM25Index` in memory, `JsonBM25Index` on disk | none |
  | `ParentStore` | `SqlParentStore` on PostgreSQL or SQLite | `sql` |
  | `Cache` | `RedisCache` | `redis` |
  | `Reranker` | `FlashrankReranker` | `flashrank` |
  | `Reranker` | `CrossEncoderReranker` | `cross-encoder` |
  | `Embedder` and `TokenCounter` | `SentenceTransformerEmbedder` | `local` |
  | `LLM` | `LlamaCppLLM` | `local` |
  | `Embedder` and `TokenCounter` | `QvacEmbedder` | `qvac` |
  | `LLM` | `QvacLLM` | `qvac` |

- `services/qvac-worker`, the local service that runs the models of the `qvac` adapters.

- A format for golden sets, and its loader (`load_golden`).

**`agentic-rag-code`**

- `arag-code index` refuses to update an index made before 2026-12-27, because its list of files (`*.files.db`) does not say what it is. Delete the whole folder of the indexes, not only that file, and index every repository again. By default the folder is `~/.cache/arag-code`, and it also has the `--semantic` indexes.
- `arag-code index` and `arag-code query`, to index a Python and TypeScript repository and search it by words (extra `cli`), or also by meaning with `--semantic` (extra `semantic`).
- `CodeRetriever`: the search of the engine on code, plus what the found symbols call and what calls them.
- A graph of symbols, imports and calls for Python and TypeScript (`build_graph`), kept in SQLite (`SqliteCodeGraphStore`).
- `RepositoryIndexer` keeps the index of a repository up to date. Give it the `cache` of the answers, if there is one: each complete run drops the answers of the repository.

### Removed

- `GenerationConfig` and `EngineConfig.generation`, which had no settings. Since 2026-12-27 `EngineConfig` refuses `generation`, so remove it from saved settings.

### Known limits

- The `pdf` extra installs PyMuPDF, which is AGPL-3.0 or commercial, while the engine is MIT. The README says what this means.
- `SqliteVectorStore` keeps every namespace it searched in the memory of the process, about 4 KB for each vector of 1,024 dimensions. Its file must be on a local disk.
- There is no tool yet to measure retrieval on a golden set.

[Unreleased]: https://github.com/BitPolito/Agentic-RAG/commits/main
