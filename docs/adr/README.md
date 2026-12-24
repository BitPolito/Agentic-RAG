# Architecture Decision Records

Each ADR records one significant decision: its context, the decision itself, and the consequences.

- **File name:** `NNNN-kebab-title.md`.
- **Status:** one of Proposed, Accepted, Superseded by NNNN, or Deprecated.
- **When an ADR is required:** any change to a port, a public contract (for example `EvidencePack` or the QVAC HTTP contract), the repository layout, or the core tooling.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-ports-and-adapters.md) | Hexagonal architecture with ports and adapters | Proposed |
| [0002](0002-uv-workspace-monorepo.md) | uv workspace monorepo for engine, code-rag and research | Proposed |
| [0003](0003-qvac-as-optional-adapter.md) | QVAC as an optional adapter, not the engine runtime | Proposed |
| [0004](0004-copy-then-migrate-from-academy.md) | Copy from Academy now, migrate Academy later | Proposed |
| [0005](0005-port-signatures.md) | Port signatures | Accepted |
| [0006](0006-vector-store.md) | Vector store | Accepted |
| [0007](0007-task-graph-model.md) | Task graph model | Accepted |
| [0008](0008-code-graph-store.md) | Code graph model and CodeGraphStore port | Accepted |
| [0009](0009-cache-port-versions.md) | Versions and kinds in the cache port | Accepted |
| [0010](0010-code-chunks.md) | Line range and parent of a code chunk | Accepted |
| [0011](0011-parsing-process.md) | Parsing in a separate process | Accepted |
| [0012](0012-evidence-markers.md) | Evidence markers and the text of the passages | Accepted |
| [0013](0013-qvac-http-contract.md) | The HTTP contract of the QVAC worker | Proposed |
