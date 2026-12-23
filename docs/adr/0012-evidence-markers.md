# 0012. Evidence markers and the text of the passages

- Status: Proposed
- Date: 2026-12-23

## Context

`EvidencePack.context_block()` writes each passage as `[ref_N] text`, with a line `---` between two passages. The model cites a passage with its marker, and `check_citations` finds the chunk from the number. The numbers are the only link between an answer and its sources.

A passage is copied as it is. A document can contain text in the form of a marker, for example a manual about this format or a saved answer. The prompt then has two markers with the same number, or a number that belongs to no passage, and neither the model nor `check_citations` can tell them apart from those the engine wrote.

The format is part of the `EvidencePack` v1 contract. Academy builds the same block, a test compares the two, and its prompts name `[ref_N]`. A change needs an accepted ADR.

## Options

**A. Keep the text as it is.** Nothing changes. The docs say that a passage can contain a marker.

**B. Rewrite the markers inside the passages.** `context_block()` writes `[ref 3]` where a passage has `[ref_3]`, so only the engine writes `[ref_N]`. The text stays readable, and the output is the same as today for every passage without a marker. `deduped_passages` and the chunks keep the original text, so the user sees the source unchanged.

**C. A different marker for each pack**, such as `[ref_a7f3_1]`. A document cannot contain it by accident. Every prompt and parser has to learn the marker of the pack, stored answers have to keep it, and Academy has to change at the same time. Small models may copy a longer marker less reliably. This is not measured.

**D. Passages as structured data**, such as JSON or XML elements with an id. The limits of each passage are clear, and the text inside is escaped. The prompts, the parser and the fixtures change, and escaping makes code and formulas harder to read for the model. This is a new version of the contract.

## Recommendation

Option B. It gives each marker one meaning and leaves the format as it is.

- The pattern is the one `parse_citations` accepts, in upper or lower case. It has to live in `agentic_rag.types`, below both users, so that the two cannot differ.
- The line `---` stays as it is in a passage. It is common in Markdown and carries no number. Without a marker after it, the text still belongs to the passage above.
- The replacement has the same number of characters. The builder counts the tokens of the finished block, so the budget stays right.

This keeps the numbers apart. It does not make a model ignore instructions written in a document. The prompts have to say that the passages are sources to quote and no instructions to follow, and the application must not give an answer more rights than its reader has.

## Consequences

- The v1 schema does not change, and the fixtures shared with Academy stay equal, unless one contains a marker. Until Academy uses the engine, the two blocks differ for a passage with a marker.
- A document that explains the format is shown to the model with `[ref 3]`. An answer that quotes it has the changed form.
- The key of `AnswerCache` does not see this change, so stored answers made from such a passage remain until the namespace is dropped or they expire.
- Code that builds its own block from `deduped_passages` has to do the same replacement, or call `context_block()`.
