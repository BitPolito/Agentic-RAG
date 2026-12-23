# agentic-rag-code

`agentic-rag-code` is the AST-aware code retrieval extension, imported as `agentic_rag_code`. It provides:

- tree-sitter parsing for Python and TypeScript;
- a symbol and call graph;
- symbol-level chunking;
- a code retriever that returns standard evidence packs.

It depends only on the public ports and types of `agentic_rag`. The design is described in `docs/specs/2026-10-16-agentic-rag-design.md` (section 6).

## Command line

Install the package with the `cli` extra, and git.

```bash
arag-code index path/to/repository --namespace my-repo
arag-code query "send a request with redirects" --namespace my-repo
```

`index` can be run again at any time: it writes only the files that changed and removes those that are gone. It reads Python and TypeScript files (`.py`, `.ts` and `.tsx`), and leaves out what `.gitignore` lists, virtual environments, `node_modules`, symbolic links, generated and minified files, and files over 1 MB. To follow the imports of TypeScript it also reads `tsconfig.json` and `package.json`. The index is kept in `~/.cache/arag-code`, or in the folder given with `--index-dir`.

`query` prints what `CodeRetriever` finds: the best symbols, then, with an indent, what they call and what calls them. It searches by words only, and says so. Search by meaning needs a vector store that keeps its vectors on disk, which the engine does not have yet.
