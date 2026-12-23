# 0010. Line range and parent of a code chunk

- Status: Proposed
- Date: 2026-12-23

## Context

The chunker of #39 turns the symbols of a file into `Chunk` and `ParentChunk` objects of the engine. The spike in #16 left two questions open.

**A chunk cannot say which lines it holds.** Evidence from code has to name a symbol and a line range, and `CitationAnchor` has the fields for both. `EvidencePackBuilder` builds the anchor from the `Chunk` alone, and `Chunk` has neither. Passing them is not even an error: `Chunk(..., line_start=3)` drops the value.

**The documents disagree on the parent.** In ADR-0005 the parent of a chunk is the symbol itself. In spec §6 and in #39 it is the enclosing class or module.

## Decision

### 1. The parent of a code chunk is its own symbol

`parent_id` is the symbol id of ADR-0008, and the `ParentChunk` with that id has the whole source of the symbol. A short function is one chunk whose text equals its parent. A long one is split into several chunks that share the parent, so finding a part shows the whole.

The lines of a class or a module that are in none of its symbols, such as attributes, constants and imports, become chunks of that class or module. The enclosing class of a method is reached through the `defines` edge of the graph.

### 2. `Chunk` gets two optional fields

```python
class Chunk(BaseModel):
    ...
    token_count: int
    line_start: int | None = None
    line_end: int | None = None
```

Lines are 1-based and inclusive, as in ADR-0008, and one chunk is always one run of lines. Chunks of prose leave both fields empty.

There is no `symbol` field, although #16 proposed one: with the first decision it would always equal `parent_id`. The file is `doc_id`. The `make_anchor` function of the code retriever has all it needs.

`ParentChunk` does not change, because the lines of a whole symbol are in the graph.

## Measurements

I built the chunks of three packages with the extractor of #36, and searched them with the in-memory stores and the real `EvidencePackBuilder`. Each of the 150 queries for a package is the first line of a docstring, and the symbol it comes from is the one wanted. The budget is the default 2,000 tokens, counted as words and punctuation marks.

Symbols found by the search that the evidence pack also cites:

| Results per query | Parent | engine | httpx | pydantic |
|---|---|---|---|---|
| 5, the default | own symbol | 96% | 96% | 95% |
| 5, the default | enclosing scope | 88% | 72% | 90% |
| 10 | own symbol | 82% | 82% | 76% |
| 10 | enclosing scope | 64% | 57% | 69% |

There are two causes. The builder shows one entry for each parent, so two methods of one class share one citation. And the text of the enclosing scope is often too long: it exceeds the whole budget for 1,794 of the 2,927 chunks of pydantic, against 348 when the parent is the symbol.

For the wanted symbol alone the two are close. With 5 results it is cited in 137, 129 and 107 packs with its own symbol as parent, and in 139, 124 and 109 with the enclosing scope. The gain is in the other symbols, which matter because the benchmark measures recall over all the symbols a fix touches.

The embedder only compares character trigrams, so these numbers describe how the pack is built. They say nothing about the quality of the search. The table in #16 left out the code of classes and modules and showed a larger difference; this one replaces it.

## Effect on what exists

I tried the two fields on a copy of the engine.

- **Saved BM25 indexes.** `JsonBM25Index` reads files written before the change, with both fields empty. Nothing has to be ingested again. Each saved chunk grows by 36 bytes when the fields are empty. An older version of the engine reads new files too, but loses the lines without an error.
- **Other stores.** `SqlParentStore` keeps only parents, so its table needs no migration. The in-memory stores keep the object as it is. A vector store that saves each field in a column has to add these two. `make_chunk` in the conformance suite sets every field, so once it sets these, a store that loses them fails the suite.
- **`EvidencePackBuilder`.** No change. For a symbol split into several chunks, the pack has one entry with the text of the whole symbol, and the lines in the anchor are those of the best chunk.
- **`EvidencePack` v1.** No change, because the anchor already has the fields.
- **Ingestion of prose.** No change. The 510 engine tests on types, contracts, evidence, chunking and stores pass on the copy.

## Alternatives

**The enclosing scope as parent**, as in the spec. A method would come with the rest of its class, which helps the model when the class is small. It is rejected for the citations it loses, and because the retriever can still add the class through the graph when the budget allows it.

**The parent of a class or module without the code of its symbols.** The packs would be shorter, and cite between 0 and 2 points more with 5 results. It is rejected because a class found by the search, or reached through the graph, would come without its methods. It needs no change to a type, so it can be tried again when real queries exist.

**A subclass `CodeChunk` in `agentic_rag_code`.** The engine would not change. It is rejected because the stores return plain chunks: `JsonBM25Index` gives back a `Chunk` without the lines.

**The line range inside the chunk id.** It works with every store today. It is rejected because the retriever would have to take ids apart, which ADR-0008 forbids for symbols.

## Consequences

- Spec §6 ("with its enclosing scope as the parent") and the scope of #39 change to match the first decision.
- `ParentStore` has one record for each symbol, as ADR-0008 already requires for the text of the neighbours.
- A method is saved in its own record, in the record of its class and in that of its module, so the text of a file is stored 2.3 to 2.6 times in the packages measured.
- When a class and one of its methods are both found, the method appears twice in the pack. In the measurements this was between 1% and 4% of the lines shown.
- The two fields are a change to the engine and come before #39, in their own pull request.
