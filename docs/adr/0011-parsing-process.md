# 0011. Parsing in a separate process

- Status: Proposed
- Date: 2026-12-23

## Context

The parsers run in the process of the application, and read files that other people upload. The limits on size, parts and pages (#142) are checked before a file is parsed. They do not bound the time and the memory of the parsing itself, which depend on the content of each page. The engine cannot stop a parser that has started, because Python has no safe way to stop a thread.

**Threads.** The documentation of PyMuPDF says that it does not support use from several threads, and that this may give wrong results or crash Python. It recommends processes. ADR-0005 tells async applications to call the engine with `asyncio.to_thread`, so two PDFs can be parsed at the same time in two threads. A local test with 8 threads gave no error, which does not prove that it is safe.

## Options

**A. Keep parsing in the process.** Nothing to build. The application parses one PDF at a time, with a lock or a single worker thread, and accepts that a slow file holds that worker until it ends.

**B. The application isolates the whole ingestion.** It runs ingestion in a worker process or container with its own limits. The engine does not change, but every application has to build this, and a limit stops the embedding too. The worker loads the models, so each restart is expensive.

**C. The engine offers a wrapper that parses each file in a new process.** The wrapper is itself a `Parser`: it holds another parser and a limit of time and one of memory. It starts a process, passes it the path, and receives the `Document`. When a limit is reached it ends the process and raises `UnreadableDocument`.

**D. The same wrapper over a pool of processes.** It saves the start of a process for each file. The pool of the standard library cannot stop one running task, and a worker that ends early breaks the whole pool, so the engine would need its own pool.

## Recommendation

Option C, as a choice of the application. `Parser` does not change, and an application adds the wrapper where it builds its `ParserRegistry`.

- **Threads.** Each process parses one file with one thread, so several threads of the application can parse PDFs at once. Without the wrapper, the application has to parse one PDF at a time. The docs should say so whatever the decision is.
- **Start method.** `spawn`, on every system. `fork` copies a process that has threads and loaded models. With `spawn` the parser has to be picklable, and the script that starts the application needs the usual `if __name__ == "__main__"` guard.
- **Time.** The parent waits up to the limit, then ends the process.
- **Memory.** On Linux the process can lower its own limit with `resource.setrlimit(RLIMIT_AS)` before it parses. On macOS this call fails, and Windows has no `resource` module. There the wrapper has only the limit of time, and has to say so instead of ignoring the setting.
- **What it does not do.** The process has the same user, files and network as the application. This is a limit on resources and no sandbox.

## Measurements

On an Apple laptop with macOS, for a generated PDF with 35 lines on each page, the median of three runs:

| Pages | In the process | In a new process |
|---|---|---|
| 1 | 0.07 s | 0.92 s |
| 100 | 6.31 s | 7.28 s |

The start of the process and its imports cost about 0.9 s for each file. The documents were equal. In a prototype with `spawn`, a limit of 2 s stopped the parsing of the second file after 2.0 s.

The limit of memory on Linux is not tested yet.

## Consequences

- An application that uses the wrapper gets an error for a file over the limits, and keeps running.
- Ingesting many small files takes longer. A second level of the wrapper that parses several files in one process can come later if this matters.
- The tests of the wrapper need a real process, a limit that is reached, and a parser that ends its process.
- Default limits need a measure on real course files before they are chosen.
