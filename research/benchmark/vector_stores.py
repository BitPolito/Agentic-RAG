# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "faiss-cpu==1.16.1",
#     "lancedb==0.42.1",
#     "numpy>=2",
#     "psutil>=7",
#     "sqlite-vec==0.1.9",
# ]
# ///
# The methods with the names of the port need no other explanation.
# ruff: noqa: D102, D107
"""Compare the vector stores of ADR-0006.

Run all of it with one command:

    uv run research/benchmark/vector_stores.py

The vectors are synthetic, so the results show the cost of each store and nothing about the
quality of a search. Each store and size runs in its own process. The results are added to
`vector_stores.jsonl`, and printed as tables at the end.
"""

import argparse
import json
import platform
import random
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import psutil

Matrix = np.ndarray[Any, np.dtype[np.float32]]
Hit = tuple[str, str, float]  # id, text, cosine similarity

K = 20
CHUNKS = 20  # in each document
NAMESPACES = 100  # in the test with many
SECONDS = 8.0  # limit for each measurement
CRASHES = 20


class Sqlite:
    """The part that FAISS and sqlite-vec share: a SQLite file with the text of the chunks."""

    def __init__(self, folder: Path, dimension: int) -> None:
        self.dimension = dimension
        self.local = threading.local()
        self.path = folder / "store.db"
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS chunks (row INTEGER PRIMARY KEY, namespace TEXT, doc TEXT,"
            " id TEXT, text TEXT)"
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS docs ON chunks (namespace, doc)")

    @property
    def db(self) -> sqlite3.Connection:
        """Return the connection of this thread."""
        if not hasattr(self.local, "db"):
            self.local.db = db = sqlite3.connect(self.path, isolation_level=None, timeout=30)
            db.execute("PRAGMA journal_mode = WAL")
            self.prepare(db)
        return self.local.db  # type: ignore[no-any-return]

    def prepare(self, db: sqlite3.Connection) -> None:
        pass

    def finish(self) -> None:
        pass

    def maintain(self) -> None:
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def load(
        self, ns: str, docs: Sequence[str], ids: Sequence[str], texts: Sequence[str], data: Matrix
    ) -> None:
        self.write(ns, None, docs, ids, texts, data)

    def replace(
        self, ns: str, doc: str, ids: Sequence[str], texts: Sequence[str], data: Matrix
    ) -> None:
        self.write(ns, doc, [doc] * len(ids), ids, texts, data)

    def delete(self, ns: str, doc: str) -> None:
        self.write(ns, doc, [], [], [], np.empty((0, self.dimension), np.float32))

    def write(
        self,
        ns: str,
        old: str | None,
        docs: Sequence[str],
        ids: Sequence[str],
        texts: Sequence[str],
        data: Matrix,
    ) -> None:
        db = self.db
        db.execute("BEGIN IMMEDIATE")
        try:
            gone = [] if old is None else self.rows(ns, [old])
            db.executemany("DELETE FROM chunks WHERE row = ?", [(row,) for row in gone])
            (last,) = db.execute("SELECT coalesce(max(row), 0) FROM chunks").fetchone()
            last = max([last, *gone])
            rows = list(range(last + 1, last + 1 + len(ids)))
            db.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                zip(rows, [ns] * len(ids), docs, ids, texts, strict=True),
            )
            self.write_vectors(ns, gone, rows, data)
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        self.written(ns, gone, rows, data)

    def write_vectors(self, ns: str, gone: list[int], rows: list[int], data: Matrix) -> None:
        raise NotImplementedError

    def written(self, ns: str, gone: list[int], rows: list[int], data: Matrix) -> None:
        pass

    def rows(self, ns: str, docs: Sequence[str]) -> list[int]:
        marks = ", ".join("?" * len(docs))
        found = self.db.execute(
            f"SELECT row FROM chunks WHERE namespace = ? AND doc IN ({marks})", (ns, *docs)
        )
        return [row for (row,) in found]

    def texts(self, scores: dict[int, float]) -> list[Hit]:
        marks = ", ".join("?" * len(scores))
        found = self.db.execute(
            f"SELECT row, id, text FROM chunks WHERE row IN ({marks})", list(scores)
        )
        hits = {row: (id_, text, scores[row]) for row, id_, text in found}
        return [hits[row] for row in scores]


class Faiss(Sqlite):
    """Vectors in SQLite. The index of a namespace is in memory, built by its first search."""

    ivf = False

    def __init__(self, folder: Path, dimension: int) -> None:
        self.lock = threading.Lock()
        self.indexes: dict[str, Any] = {}
        super().__init__(folder, dimension)
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (row INTEGER PRIMARY KEY, vector BLOB)")

    def write_vectors(self, ns: str, gone: list[int], rows: list[int], data: Matrix) -> None:
        self.db.executemany("DELETE FROM vectors WHERE row = ?", [(row,) for row in gone])
        self.db.executemany(
            "INSERT INTO vectors VALUES (?, ?)",
            ((row, vector.tobytes()) for row, vector in zip(rows, data, strict=True)),
        )

    def written(self, ns: str, gone: list[int], rows: list[int], data: Matrix) -> None:
        with self.lock:
            if index := self.indexes.get(ns):
                if gone:
                    index.remove_ids(np.array(gone, np.int64))
                if rows:
                    index.add_with_ids(data, np.array(rows, np.int64))

    def index(self, ns: str) -> Any:
        # Changes when another connection writes, so writes of other processes are seen. The
        # connections of this benchmark write in one thread, which also updates the index.
        (version,) = self.db.execute("PRAGMA data_version").fetchone()
        with self.lock:
            if getattr(self.local, "version", version) != version:
                self.indexes.clear()
            self.local.version = version
            if ns not in self.indexes:
                self.indexes[ns] = self.build(ns)
            return self.indexes[ns]

    def build(self, ns: str) -> Any:
        (count,) = self.db.execute(
            "SELECT count(*) FROM chunks WHERE namespace = ?", (ns,)
        ).fetchone()
        rows = np.empty(count, np.int64)
        data = np.empty((count, self.dimension), np.float32)
        found = self.db.execute(
            "SELECT row, vector FROM chunks JOIN vectors USING (row) WHERE namespace = ?", (ns,)
        )
        for place, (row, vector) in enumerate(found):
            rows[place] = row
            data[place] = np.frombuffer(vector, np.float32)
        return self.make_index(data, rows)

    def make_index(self, data: Matrix, rows: Any) -> Any:
        import faiss

        count = len(rows)
        flat = faiss.IndexFlatIP(self.dimension)
        if not self.ivf:
            index = faiss.IndexIDMap2(flat)
        else:
            lists = int(4 * count**0.5)
            index = faiss.IndexIVFFlat(flat, self.dimension, lists, faiss.METRIC_INNER_PRODUCT)
            index.nprobe = max(lists // 50, 8)
            index.cp.niter = 5
            sample = np.random.default_rng(0).choice(count, min(count, 40 * lists), replace=False)
            index.train(data[sample])
        index.add_with_ids(data, rows)
        return index

    def search(
        self, ns: str, vector: Matrix, k: int, docs: Sequence[str] | None = None
    ) -> list[Hit]:
        index = self.index(ns)
        options = None if docs is None else self.only(self.rows(ns, docs), index)
        scores, rows = index.search(vector[None], k, params=options)
        found = zip(rows[0].tolist(), scores[0].tolist(), strict=True)
        return self.texts({row: score for row, score in found if row >= 0})

    def only(self, rows: list[int], index: Any) -> Any:
        import faiss

        chosen = faiss.IDSelectorBatch(np.array(rows, np.int64))
        if self.ivf:
            return faiss.SearchParametersIVF(sel=chosen, nprobe=index.nlist)
        return faiss.SearchParameters(sel=chosen)


class FaissIvf(Faiss):
    """The same, with an approximate index."""

    ivf = True


class MemoryIndex:
    """The part of a FAISS index that `Faiss` uses, in NumPy."""

    def __init__(self, data: Matrix, ids: Any) -> None:
        self.data, self.ids, self.count = data, ids, len(ids)

    def remove_ids(self, gone: Any) -> None:
        # The last vectors move to the empty places, so little is copied.
        for place in np.flatnonzero(np.isin(self.ids[: self.count], gone))[::-1]:
            self.count -= 1
            self.data[place], self.ids[place] = self.data[self.count], self.ids[self.count]

    def add_with_ids(self, data: Matrix, ids: Any) -> None:
        end = self.count + len(ids)
        if end > len(self.ids):
            room = end // 10 + 1
            self.data = np.concatenate(
                [self.data[: self.count], data, np.empty_like(self.data[:room])]
            )
            self.ids = np.concatenate([self.ids[: self.count], ids, np.zeros(room, np.int64)])
        else:
            self.data[self.count : end], self.ids[self.count : end] = data, ids
        self.count = end

    def search(self, vectors: Matrix, k: int, params: Any = None) -> tuple[Any, Any]:
        data, ids = self.data[: self.count], self.ids[: self.count]
        if params is not None:
            chosen = np.flatnonzero(np.isin(ids, params))
            data, ids = data[chosen], ids[chosen]
        scores = data @ vectors[0]
        k = min(k, len(ids))
        best = np.argpartition(-scores, k - 1)[:k]
        best = best[np.argsort(-scores[best])]
        return scores[best][None], ids[best][None]


class Numpy(Faiss):
    """The same as `Faiss`, with a matrix instead of its index."""

    def make_index(self, data: Matrix, rows: Any) -> Any:
        return MemoryIndex(data, rows)

    def only(self, rows: list[int], index: Any) -> Any:
        return rows


class SqliteVec(Sqlite):
    """Vectors in a table of sqlite-vec, which reads all those of the namespace."""

    def __init__(self, folder: Path, dimension: int) -> None:
        super().__init__(folder, dimension)
        # With the default of 1024 vectors a small namespace takes 4 MB.
        self.db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS vectors USING vec0(row INTEGER PRIMARY KEY,"
            f" namespace TEXT PARTITION KEY, vector FLOAT[{dimension}] distance_metric=cosine,"
            " chunk_size=256)"
        )

    def prepare(self, db: sqlite3.Connection) -> None:
        import sqlite_vec

        db.enable_load_extension(True)
        sqlite_vec.load(db)

    def write_vectors(self, ns: str, gone: list[int], rows: list[int], data: Matrix) -> None:
        self.db.executemany("DELETE FROM vectors WHERE row = ?", [(row,) for row in gone])
        self.db.executemany(
            "INSERT INTO vectors (row, namespace, vector) VALUES (?, ?, ?)",
            ((row, ns, vector.tobytes()) for row, vector in zip(rows, data, strict=True)),
        )

    def search(
        self, ns: str, vector: Matrix, k: int, docs: Sequence[str] | None = None
    ) -> list[Hit]:
        only, rows = "", []
        if docs is not None:
            rows = self.rows(ns, docs)
            only = f" AND row IN ({', '.join('?' * len(rows))})"
        found = self.db.execute(
            "SELECT row, distance FROM vectors WHERE vector MATCH ? AND k = ? AND namespace = ?"
            f"{only} ORDER BY distance",
            (vector.tobytes(), k, ns, *rows),
        )
        return self.texts({row: 1 - distance for row, distance in found})


class SqliteVecPlain(Faiss):
    """Vectors in an ordinary table. sqlite-vec only computes the distances."""

    def prepare(self, db: sqlite3.Connection) -> None:
        import sqlite_vec

        db.enable_load_extension(True)
        sqlite_vec.load(db)

    def search(
        self, ns: str, vector: Matrix, k: int, docs: Sequence[str] | None = None
    ) -> list[Hit]:
        only = "" if docs is None else f" AND doc IN ({', '.join('?' * len(docs))})"
        found = self.db.execute(
            "SELECT row, vec_distance_cosine(vector, ?) AS distance FROM chunks JOIN vectors"
            f" USING (row) WHERE namespace = ?{only} ORDER BY distance LIMIT ?",
            (vector.tobytes(), ns, *(docs or []), k),
        )
        return self.texts({row: 1 - distance for row, distance in found})


class Lance:
    """One table for each namespace."""

    indexed = False

    def __init__(self, folder: Path, dimension: int) -> None:
        import lancedb
        import pyarrow as pa

        # Zero makes every read look for the writes of other processes.
        self.db = lancedb.connect(folder / "lance", read_consistency_interval=timedelta(0))
        self.schema = pa.schema(
            [
                ("id", pa.string()),
                ("doc", pa.string()),
                ("text", pa.string()),
                ("vector", pa.list_(pa.float32(), dimension)),
            ]
        )
        self.tables: dict[str, Any] = {}

    def table(self, ns: str) -> Any:
        if ns not in self.tables:
            self.tables[ns] = self.db.create_table(ns, schema=self.schema, exist_ok=True)
        return self.tables[ns]

    def arrow(
        self, docs: Sequence[str], ids: Sequence[str], texts: Sequence[str], data: Matrix
    ) -> Any:
        import pyarrow as pa

        vectors = pa.FixedSizeListArray.from_arrays(pa.array(data.reshape(-1)), data.shape[1])
        return pa.table([ids, docs, texts, vectors], schema=self.schema)

    def load(
        self, ns: str, docs: Sequence[str], ids: Sequence[str], texts: Sequence[str], data: Matrix
    ) -> None:
        self.table(ns).add(self.arrow(docs, ids, texts, data))

    def finish(self) -> None:
        from lancedb.index import IvfPq

        if self.indexed:
            for table in self.tables.values():
                table.create_index("vector", config=IvfPq(distance_type="cosine"))

    def replace(
        self, ns: str, doc: str, ids: Sequence[str], texts: Sequence[str], data: Matrix
    ) -> None:
        # One commit, so a crash leaves the old version or the new one.
        (
            self.table(ns)
            .merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .when_not_matched_by_source_delete(f"doc = '{doc}'")
            .execute(self.arrow([doc] * len(ids), ids, texts, data))
        )

    def delete(self, ns: str, doc: str) -> None:
        self.table(ns).delete(f"doc = '{doc}'")

    def maintain(self) -> None:
        for table in self.tables.values():
            table.optimize(cleanup_older_than=timedelta(0))

    def search(
        self, ns: str, vector: Matrix, k: int, docs: Sequence[str] | None = None
    ) -> list[Hit]:
        query = self.table(ns).search(vector).distance_type("cosine").limit(k)
        if self.indexed:
            query = query.refine_factor(10)
        if docs is not None:
            query = query.where(f"doc IN ({', '.join(repr(doc) for doc in docs)})")
        found = query.select(["id", "text", "_distance"]).to_arrow().to_pydict()
        return [
            (id_, text, 1 - distance)
            for id_, text, distance in zip(
                found["id"], found["text"], found["_distance"], strict=True
            )
        ]


class LanceTwoCommits(Lance):
    """The same, with a faster `replace` that a crash can cut in half.

    The crash test must find lost documents here, or it finds nothing anywhere.
    """

    def replace(
        self, ns: str, doc: str, ids: Sequence[str], texts: Sequence[str], data: Matrix
    ) -> None:
        self.delete(ns, doc)
        self.load(ns, [doc] * len(ids), ids, texts, data)


class LanceIvf(Lance):
    """The same, with the default approximate index."""

    indexed = True


STORES: dict[str, Any] = {
    "numpy": Numpy,
    "faiss-flat": Faiss,
    "faiss-ivf": FaissIvf,
    "sqlite-vec": SqliteVec,
    "sqlite-vec-plain": SqliteVecPlain,
    "lancedb-flat": Lance,
    "lancedb-two-commits": LanceTwoCommits,
    "lancedb-ivf": LanceIvf,
}
APPROXIMATE = {"faiss-ivf", "lancedb-ivf"}


def make_vectors(count: int, dimension: int) -> tuple[Matrix, Matrix]:
    """Make unit vectors with topics, documents and few real dimensions, and 200 queries.

    Two random chunks have a cosine of about 0.7, as in common embedding models, two of the same
    topic 0.9, and a query is close to one chunk.
    """
    rng = np.random.default_rng(0)

    def normal(*shape: int) -> Matrix:
        return rng.standard_normal(shape, np.float32)

    basis = normal(64, dimension) / dimension**0.5
    common = normal(1, dimension) / dimension**0.5 * 15
    topics = normal(max(count // 500, 20), 64)
    docs = (count + CHUNKS - 1) // CHUNKS
    hidden = topics[rng.integers(len(topics), size=docs)] + 0.5 * normal(docs, 64)
    points = np.repeat(hidden, CHUNKS, axis=0)[:count] + 0.5 * normal(count, 64)
    asked = points[rng.integers(count, size=200)] + 0.5 * normal(200, 64)

    def finish(latent: Matrix) -> Matrix:
        out = np.empty((len(latent), dimension), np.float32)
        for start in range(0, len(latent), 10_000):
            part = latent[start : start + 10_000] @ basis + common
            part += normal(*part.shape) * (2 / dimension**0.5)
            out[start : start + 10_000] = part / np.linalg.norm(part, axis=1, keepdims=True)
        return out

    return finish(points), finish(asked)


def timed(calls: Iterator[Callable[[], object]]) -> tuple[list[float], list[Any]]:
    """Run the calls until they end or the time is over, and return milliseconds and results."""
    times, results = [], []
    end = time.perf_counter() + SECONDS
    for call in calls:
        start = time.perf_counter()
        results.append(call())
        times.append((time.perf_counter() - start) * 1000)
        if time.perf_counter() > end:
            break
    return times, results


def spread(name: str, times: list[float]) -> dict[str, float]:
    """Return the median and the 95th percentile."""
    p50, p95 = np.percentile(times, [50, 95])
    return {f"{name}_p50_ms": round(float(p50), 2), f"{name}_p95_ms": round(float(p95), 2)}


def make_texts(count: int) -> list[str]:
    """Return texts of 800 characters that compress like code, not like one repeated line."""
    rng = random.Random(0)
    words = ["".join(rng.choices("abcdefghijklmnopqrstuvwxyz_", k=7)) for _ in range(20_000)]
    return [" ".join(rng.choices(words, k=100)) for _ in range(count)]


def names(doc: int) -> list[str]:
    """Return the ids of the chunks of a document."""
    return [f"doc{doc}@{chunk}" for chunk in range(CHUNKS)]


def size_mb(folder: Path) -> int:
    """Return the size of the files."""
    return round(sum(file.stat().st_size for file in folder.rglob("*") if file.is_file()) / 1e6)


def child(mode: str, *arguments: object) -> list[str]:
    """Return the command that runs a part of this script in a new process."""
    return [sys.executable, __file__, "--child", mode, *map(str, arguments)]


def measure(name: str, count: int, dimension: int, many: bool, folder: Path) -> dict[str, Any]:
    """Measure one store with one number of vectors."""
    vectors, queries = make_vectors(count, dimension)
    texts = make_texts(count)
    parts = NAMESPACES if many else 1
    part = count // parts
    store = STORES[name](folder, dimension)
    result: dict[str, Any] = {
        "store": name,
        "vectors": count,
        "dimension": dimension,
        "namespaces": parts,
        "machine": f"{cpu()}, {psutil.cpu_count()} threads, {platform.system()}",
    }

    start = time.perf_counter()
    for number in range(parts):
        first, last = number * part, (number + 1) * part
        for begin in range(first, last, 50_000):
            rows = range(begin, min(begin + 50_000, last))
            store.load(
                f"n{number}",
                [f"doc{row // CHUNKS}" for row in rows],
                [f"doc{row // CHUNKS}@{row % CHUNKS}" for row in rows],
                texts[rows.start : rows.stop],
                vectors[rows.start : rows.stop],
            )
    store.finish()
    result["load_s"] = round(time.perf_counter() - start, 1)
    store.maintain()
    result["disk_mb"] = size_mb(folder)

    def space(query: int) -> int:
        return query % parts

    def exact(query: int) -> list[str]:
        first = space(query) * part
        scores = vectors[first : first + part] @ queries[query]
        best = np.argpartition(-scores, K)[:K]
        return [f"doc{(first + row) // CHUNKS}@{(first + row) % CHUNKS}" for row in best]

    def search(query: int) -> list[Hit]:
        return store.search(f"n{space(query)}", queries[query], K)  # type: ignore[no-any-return]

    np.savez(folder.parent / "queries.npz", queries=queries)
    restart = child("restart", name, folder, dimension, parts)
    result |= json.loads(subprocess.run(restart, check=True, capture_output=True).stdout)

    for number in range(parts):
        search(number)  # the first search of a namespace is measured after the restart
    truth_times, truth = timed(lambda q=q: exact(q) for q in range(len(queries)))
    result |= spread("reference", truth_times)
    times, found = timed(lambda q=q: search(q) for q in range(len(queries)))
    result |= spread("search", times)
    pairs = list(zip(truth, found, strict=False))
    result["recall"] = round(
        sum(len(set(a) & {hit[0] for hit in b}) for a, b in pairs) / (K * len(pairs)), 3
    )

    with ThreadPoolExecutor(4) as pool:
        start, done = time.perf_counter(), 0
        while time.perf_counter() - start < SECONDS / 4:
            done += len(list(pool.map(search, range(8))))
        result["searches_per_s_4_threads"] = round(done / (time.perf_counter() - start))

    def filtered(query: int) -> list[Hit]:
        first = space(query) * part // CHUNKS
        docs = [f"doc{first + number}" for number in range(5)]
        hits = store.search(f"n{space(query)}", queries[query], K, docs)
        assert len(hits) == K
        assert {hit[0].split("@")[0] for hit in hits} <= set(docs)
        return hits  # type: ignore[no-any-return]

    result |= spread("filtered", timed(lambda q=q: filtered(q) for q in range(50))[0])

    rng = random.Random(0)
    chosen = rng.sample(range(count // CHUNKS), min(200, count // CHUNKS // 10))

    def replace(doc: int) -> None:
        ns = f"n{doc * CHUNKS // part}"
        rows = slice(doc * CHUNKS, (doc + 1) * CHUNKS)
        store.replace(ns, f"doc{doc}", names(doc), texts[rows], vectors[rows][::-1])

    times, _ = timed(lambda d=d: replace(d) for d in chosen)
    result |= spread("replace", times)
    result["replaced"] = len(times)
    times, _ = timed(lambda d=d: store.delete(f"n{d * CHUNKS // part}", f"doc{d}") for d in chosen)
    result |= spread("delete", times)
    result["disk_after_writes_mb"] = size_mb(folder)
    times, _ = timed(lambda q=q: search(q) for q in range(len(queries)))
    result |= spread("search_after_writes", times)
    start = time.perf_counter()
    store.maintain()
    result["maintain_s"] = round(time.perf_counter() - start, 2)
    result["disk_after_maintain_mb"] = size_mb(folder)
    return result


def restart(name: str, folder: Path, dimension: int, parts: int) -> None:
    """Open a store that exists, and print how long the first answer takes and the memory used."""
    queries = np.load(folder.parent / "queries.npz")["queries"]
    import faiss  # noqa: F401
    import lancedb  # noqa: F401
    import sqlite_vec  # noqa: F401

    memory = psutil.Process().memory_info
    before = memory().rss
    start = time.perf_counter()
    store = STORES[name](folder, dimension)
    store.search("n0", queries[0], K)
    first = (time.perf_counter() - start) * 1000
    timed(lambda q=q: store.search(f"n{q % parts}", queries[q], K) for q in range(len(queries)))
    print(
        json.dumps({"restart_ms": round(first), "memory_mb": round((memory().rss - before) / 1e6)})
    )


def version_vectors(doc: int, version: int, dimension: int) -> Matrix:
    """Return vectors that belong to one version of one document."""
    rng = np.random.default_rng([doc, version])
    data = rng.standard_normal((1, dimension), np.float32) + 0.1 * rng.standard_normal(
        (CHUNKS, dimension), np.float32
    )
    return data / np.linalg.norm(data, axis=1, keepdims=True)


def write_forever(name: str, folder: Path, dimension: int, version: int) -> None:
    """Replace documents and print each one that is done, until the process is killed."""
    store = STORES[name](folder, dimension)
    rng = random.Random(version)
    while True:
        version += 1
        doc = rng.randrange(50)
        data = version_vectors(doc, version, dimension)
        print("start", doc, version, flush=True)
        store.replace("n0", f"doc{doc}", names(doc), [str(version)] * CHUNKS, data)
        print("done", doc, version, flush=True)


def crash(name: str, dimension: int, folder: Path) -> dict[str, Any]:
    """Kill a writer many times and check every document, also from a process left open."""
    reader = STORES[name](folder, dimension)
    saved = {doc: 0 for doc in range(50)}
    for doc in saved:
        data = version_vectors(doc, 0, dimension)
        reader.replace("n0", f"doc{doc}", names(doc), ["0"] * CHUNKS, data)
    question = version_vectors(0, 0, dimension)[0]
    reader.search("n0", question, K)
    result = {"store": name, "crashes": CRASHES, "during_a_write": 0}
    result |= {"damaged": 0, "lost": 0, "wrong_vectors": 0, "stale_reader": 0, "failed_to_open": 0}
    rng = random.Random(0)
    last = 0
    for _ in range(CRASHES):
        writer = subprocess.Popen(
            child("write", name, folder, dimension, last), stdout=subprocess.PIPE, text=True
        )
        assert writer.stdout
        lines = [writer.stdout.readline()]  # it is ready
        time.sleep(rng.uniform(0.05, 0.6))
        writer.send_signal(signal.SIGKILL)
        lines += writer.stdout.readlines()
        writer.wait()
        pending: tuple[int, int] | None = None
        for line in lines:
            word, doc, version = line.split()
            last = int(version)
            if word == "done":
                saved[int(doc)], pending = last, None
            else:
                pending = int(doc), last
        result["during_a_write"] += pending is not None

        try:
            hits = STORES[name](folder, dimension).search("n0", question, 2000)
        except Exception as error:
            result["failed_to_open"] += 1
            print(error, file=sys.stderr)
            break
        versions = defaultdict(list)
        for id_, text, _ in hits:
            versions[int(id_.split("@")[0][3:])].append(int(text))
        for doc, expected in saved.items():
            found = versions[doc]
            if len(found) != CHUNKS or len(set(found)) != 1:
                result["damaged"] += 1
                continue
            if found[0] != expected and (doc, found[0]) != pending:
                result["lost"] += 1
            saved[doc] = found[0]
            asked = version_vectors(doc, found[0], dimension)[0]
            top = reader.search("n0", asked, CHUNKS)
            right = {hit[0] for hit in top} == set(names(doc))
            result["stale_reader"] += {hit[1] for hit in top} != {str(found[0])}
            result["wrong_vectors"] += not right
    return result


def cpu() -> str:
    """Return the name of the processor."""
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":")[1].strip()
    return platform.machine()


def tables(files: Sequence[Path]) -> str:
    """Return the results as Markdown tables, one for each kind of test."""
    groups = defaultdict(list)
    for file in files:
        for line in file.read_text().splitlines():
            row = json.loads(line)
            kind = "crash" if "crashes" in row else f"{row['namespaces']} namespaces"
            groups[kind].append(row)
    out = []
    for kind, rows in sorted(groups.items()):
        order = list(STORES)
        rows.sort(key=lambda row: (row.get("vectors", 0), order.index(row["store"])))
        keys = [key for key in rows[0] if key != "namespaces"]
        out += [f"### {kind}", "", "| " + " | ".join(keys) + " |", "|---" * len(keys) + "|"]
        out += ["| " + " | ".join(str(row.get(key, "")) for key in keys) + " |" for row in rows]
        out.append("")
    return "\n".join(out)


def main() -> None:
    """Run every part in its own process, or the part that `--child` names."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else "")
    parser.add_argument("--stores", nargs="+", choices=STORES, default=list(STORES))
    parser.add_argument("--sizes", nargs="+", type=int, default=[10_000, 100_000, 500_000])
    parser.add_argument("--dimension", type=int, default=1024, help="1024 is GTE-Large")
    parser.add_argument("--output", type=Path, default=Path("vector_stores.jsonl"))
    parser.add_argument("--table", nargs="+", type=Path, help="only print these results")
    parser.add_argument("--child", nargs="+", help=argparse.SUPPRESS)
    options = parser.parse_args()

    if options.table:
        print(tables(options.table))
        return
    if options.child:
        mode, name, *rest = options.child
        if mode == "restart":
            restart(name, Path(rest[0]), int(rest[1]), int(rest[2]))
        elif mode == "write":
            write_forever(name, Path(rest[0]), int(rest[1]), int(rest[2]))
        else:
            with tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary) / "store"
                folder.mkdir()
                if mode == "crash":
                    result = crash(name, int(rest[0]), folder)
                else:
                    result = measure(name, int(rest[0]), int(rest[1]), mode == "many", folder)
            print(json.dumps(result))
        return

    failed = False
    for name in options.stores:
        modes = ["one"] if name in APPROXIMATE else ["one", "many"]
        parts = [(mode, name, size, options.dimension) for size in options.sizes for mode in modes]
        if name not in APPROXIMATE:
            parts.append(("crash", name, options.dimension))
        for part in parts:
            print(*part, file=sys.stderr, flush=True)
            done = subprocess.run(child(*part), stdout=subprocess.PIPE, text=True)
            failed |= done.returncode != 0
            with options.output.open("a") as file:
                file.write(done.stdout)
    print(tables([options.output]))
    if failed:
        sys.exit("some parts failed, see above")


if __name__ == "__main__":
    main()
