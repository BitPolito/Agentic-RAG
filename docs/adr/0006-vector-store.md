# 0006. Vector store

- Status: Proposed
- Date: 2026-12-23

## Context

The engine has only an in-memory `VectorStore`, so its vectors are lost when the process ends. The backlog asks to choose between FAISS and LanceDB with a benchmark. This ADR adds sqlite-vec, because the engine already keeps parents and the code graph in SQLite.

What the store has to do:

- **Sizes.** A book is about 900 chunks, so a course should have thousands, and tens of thousands if it is very large. A repository such as sympy has 39,000 symbols. We take 100,000 vectors as the limit of one namespace, and 500,000 to see what happens beyond it.
- **Many namespaces.** Academy has one for each course, and a search reads only one.
- **Several processes.** Academy ingests in a worker and searches in the API, so each one must see what the other wrote.
- **One document at a time.** The port has only `replace` and `delete` for a document (ADR-0005). Indexing a repository calls `replace` once for each file.

Academy stores its vectors with QVAC, which writes one HyperDB workspace for each course. The version of QVAC that Academy uses searches by text and not by vector (ADR-0005), so it cannot be the store of the engine. Academy had ChromaDB as well and removed it, because of vulnerabilities without a fix.

## Options

FAISS and NumPy only compare vectors in memory. To be a store they need a file, so in options A and B a SQLite file holds text and vectors, and the first search of a namespace loads its vectors.

| | A. SQLite and NumPy | B. SQLite and FAISS | C. sqlite-vec | D. LanceDB |
|---|---|---|---|---|
| Where a search reads | memory | memory | file | file |
| Search | exact | exact, or approximate (IVF) | exact | exact, or approximate (IVF-PQ) |
| New packages, Linux wheels | none beyond NumPy | 20 MB | 0.2 MB | 153 MB with pyarrow |
| Maturity | SQLite and NumPy | active, MIT | version 0.1.9 of March 2026, one main author, no commit since May | active, version 0.42 |
| Regular maintenance | none | none, but an approximate index has to be saved and trained again | none | `optimize`, which must not remove versions that another process is reading |

## Benchmark

`uv run research/benchmark/vector_stores.py` runs everything. These numbers come from GitHub runners with 4 threads, vectors of 1,024 dimensions as in GTE-Large, 20 results, and documents of 20 chunks. **They have not been measured on the RTX 5080 workstation yet.** No option uses the GPU, which stays free for the language model.

One namespace, median times:

| | Vectors | A. NumPy | B. FAISS exact | B. FAISS IVF | C. sqlite-vec | D. LanceDB exact | D. LanceDB IVF-PQ |
|---|---|---|---|---|---|---|---|
| Search, ms | 10,000 | 1.0 | 1.4 | 0.1 | 18 | 50 | 3.3 |
| | 100,000 | 13 | 25 | 0.5 | 176 | 290 | 4.4 |
| | 500,000 | 44 | 102 | 3.3 | 851 | 858 | 10 |
| Search in 5 documents, ms | 100,000 | 0.3 | 0.8 | 0.6 | 91 | 252 | 3.7 |
| Replace a document, ms | 10,000 | 6.0 | 1.6 | 1.7 | 1.6 | 52 | 51 |
| | 100,000 | 0.8 | 20 | 1.8 | 1.5 | 117 | 88 |
| | 500,000 | 0.9 | 125 | 3.5 | 2.1 | 371 | 510 |
| First answer after a restart, s | 100,000 | 0.3 | 0.6 | 5.0 | 0.2 | 0.5 | 0.02 |
| | 500,000 | 1.3 | 2.3 | 33 | 0.9 | 1.1 | 0.04 |
| Memory after 200 searches, MB | 100,000 | 412 | 414 | 525 | 1 | 932 | 136 |
| | 500,000 | 2,051 | 2,066 | 2,642 | 1 | 981 | 173 |
| Size on disk, MB | 100,000 | 566 | 566 | 566 | 519 | 470 | 478 |
| Recall of the best 20 | 100,000 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.90 |

100,000 vectors in 100 namespaces: a search takes 0.2 ms with A, 0.3 with B, 1.9 with C and 2.4 with D.

**Crash.** A process that replaces documents is killed 60 times for each store, at least 47 of them during a write, while another one stays open and reads. With A, B, C and D every document was the old version or the new one, no confirmed write was lost, and the open reader saw every change. As a control, LanceDB with a delete followed by an add was tested too: documents were found incomplete. Those two steps take 11 ms at 100,000 vectors instead of 117, so with LanceDB a safe `replace` costs ten times more.

**What the benchmark cannot show:**

- The vectors are synthetic, with topics and documents. The recall of the approximate indexes on real embeddings can be very different, in either direction. Exact search does not have this problem.
- Each store ran on a different runner. The same exact search in NumPy, repeated on each one, took between 11 and 14 ms at 100,000 vectors, so only large differences count. The time of a write also depends on the disk: 6.0 ms for A at 10,000 is higher than 0.8 at 100,000.
- Killing a process is not a power cut.
- An approximate index can be tuned. LanceDB ran with its default index and `refine_factor=10`, FAISS with 2% of its lists.
- sqlite-vec was also tried on an ordinary table, without its own table format. A search took 245 ms at 100,000 vectors, and a search in 5 documents 0.3 ms.

## Recommendation

**Option A: a SQLite file, and exact search in memory with NumPy.**

- At the sizes we expect it answers in 1 to 13 ms. A language model then takes seconds, so an approximate index would save time nobody notices and could lose results.
- It has the fastest `replace` at 100,000 vectors and more, and the fastest search in a few documents.
- It adds no native library, no maintenance job and no format of its own. Text and vectors are ordinary columns.
- If a namespace grows past 500,000 vectors, option B reads the same file, so nothing has to be embedded again.

It costs memory: 4 KB for each vector of 1,024 dimensions, in each process that searches. 100,000 chunks take about 410 MB in the API, and the same again in a worker if it searches too.

**Choose C instead** if memory matters more than speed: it needs almost none, and 18 ms for a course of 10,000 chunks is good enough. The risk is the project itself, which has one main author and no stable release since March.

**Choose D instead** if a single namespace will be much larger than 500,000 vectors, which we did not measure. Below that, its size, its slow `replace` and its maintenance buy nothing we need.

FAISS with an exact index is not better than NumPy here. From 100,000 vectors it takes about twice as long to search and much longer to replace, and it is one more library.

## Consequences

If option A is accepted:

- The adapter goes in `agentic_rag.adapters.vector`, behind an extra with NumPy only.
- One transaction replaces a document. The vectors in memory change after the commit, under a lock, because a search in another thread could otherwise read half of a change.
- The file keeps a counter for each namespace, which changes with every write. A process compares it before each search and loads the namespace again if another process changed it, which takes about 0.3 s for 100,000 vectors. Searching a large namespace while a worker fills it is therefore slow. If that matters, the adapter can load only the rows that changed.
- Vectors are saved with length 1, so the cosine is a product. The file remembers the number of dimensions of each namespace and refuses others.
- The file must be on a local disk, because SQLite is not safe on network drives.
- `arag-code` (#40) can search by meaning. Each `query` loads its namespace first, about 40 ms for 10,000 chunks.
- Scores will differ from those of Academy, which mixes cosine and keywords in its vector search (ADR-0005).
