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

`query` prints what `CodeRetriever` finds: the best symbols, then, with an indent, what they call and what calls them. Without other options it searches by words only, and says so.

### Search by meaning

With the `semantic` extra and the option `--semantic`, the search also finds code that shares no word with the question:

```bash
arag-code index path/to/repository --namespace my-repo --semantic
arag-code query "where do we give up on a slow server" --namespace my-repo --semantic
```

- The model is [gte-modernbert-base](https://huggingface.co/Alibaba-NLP/gte-modernbert-base), chosen in the comparison of #170. It is downloaded the first time and runs on this computer, so the code is not sent anywhere.
- Without a GPU it embeds about 1.5 to 3 passages per second on most of the processors measured in #181, and up to 10 on some recent ones for servers. So the first `index` takes minutes for a small repository, and hours for a large one. The next ones embed only the files that changed.
- The index is apart from the one by words. Give `--semantic` to both commands, and run `index` for each one that you use.
- The comparison measured the model alone, on Python, JavaScript and TypeScript. On TypeScript it was not better than the search by words.
- The search by words has a weight of 0.05 here. With that, the two searches together were better than each one alone in the mean of the three datasets (#183). To look for an exact name, the search without `--semantic` is the safer choice: such questions were not measured.
