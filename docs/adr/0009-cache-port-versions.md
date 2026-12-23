# 0009. Versions and kinds in the cache port

- Status: Accepted
- Date: 2026-12-22

## Context

The `Cache` port of ADR-0005 stores answers, so that a question with the same meaning does not run retrieval and generation again. It has `get(namespace, query)`, `put(namespace, query, value)` and `drop(namespace)`. A namespace is a set of documents, such as a course or a repository, and its cache is dropped when a document changes.

Issue #95 adds an adapter on Redis. An adapter can pass today's conformance suite and still serve wrong answers, because of two gaps in the port.

**An answer can be stored after the drop.** Generation takes seconds, and a document can be deleted in the meantime. With `DictCache`:

```python
cache.get("course", "q")  # None: request A starts and reads the old documents
cache.drop("course")  # a document is deleted
cache.put("course", "q", "answer from the deleted document")  # request A ends
cache.get("course", "q")  # "answer from the deleted document"
```

bitcoin-academy#370 lists this as a known limit: such an answer can be served for up to 24 hours.

**Kinds of answer cannot be kept apart and dropped together.** The same question can ask for an explanation or for a quiz. A tag inside the query does not separate them: in bitcoin-academy#342 the two tagged questions have a similarity of about 0.98, above the threshold of 0.92, so a quiz request could get the explanation. One namespace per kind separates them, but `drop("course")` then leaves `course-chat` and `course-quiz` in place.

## Decision

Each namespace gets a version, and each entry gets a kind.

```python
class Cache(Protocol):
    def version(self, namespace: Namespace) -> str:
        """Return the current version of the namespace. Read it before retrieval."""

    def get(self, namespace: Namespace, kind: str, query: str) -> str | None:
        """Return the value of this kind stored for this query or an equivalent one, else None."""

    def put(self, namespace: Namespace, kind: str, query: str, value: str, *, version: str) -> None:
        """Store the value. It is never returned if the namespace has changed version."""

    def drop(self, namespace: Namespace) -> None:
        """Forget every entry of the namespace, of every kind, and start a new version."""
```

A request calls `version`, then `get`, then retrieves and generates, and passes the version it read to `put`. In the example, request A stores its answer under the old version, where nobody finds it.

On Redis the version is a random token that is part of every entry's key. `drop` replaces the token and the old entries expire. A counter would be unsafe: if Redis evicts it, it restarts from zero and old entries come back.

**Who calls `drop`.** `IngestPipeline`, through an optional `cache` field, at the end of `ingest` and `delete`. If it dropped before the last write, a request could read the old documents under the new version. ADR-0005 left this call to the application, which is easy to forget: Academy clears its cache only when a course is deleted, and bitcoin-academy#370 is still open to fix that. An application that drops a whole namespace from the stores also drops it from the cache.

**When the cache fails.** Every method raises `BackendUnavailable`.

- If `version`, `get` or `put` fails, the caller continues without the cache and adds a warning.
- If `drop` fails, `ingest` or `delete` fails too, even though the stores are already up to date. Otherwise the old answers would return together with Redis. Both can be repeated safely, and repeating them drops the cache. Entries always have a limited lifetime, which bounds the damage if nobody repeats them.

The cost is that no ingestion or deletion succeeds while Redis is down.

## Alternative

The application computes the version from its documents, for example a hash of their ids and contents, and passes it to `get` and `put`. No `drop` is needed, and documents can change safely while Redis is down.

It is rejected because every application would have to compute that value for each question. The engine's stores do not list their documents, so the engine could neither compute nor check it, and a mistake gives old answers without an error. It becomes the better choice if documents must change while Redis is down.

## Consequences

- This ADR replaces the `Cache` signature of ADR-0005 and its rule that the application drops the namespace.
- Nothing in the engine calls the cache yet, so no caller breaks. `DictCache` and `CacheConformance` change with the port, and the suite gains a test for each gap above.
- `kind` is free text. It can include the model or the prompt version, so that changing either stops the reuse of older answers.
- The port cannot judge an answer. The caller must not store failed generations, or answers that depend on the conversation.
- The adapter on Redis (#95) finds only the identical question. Three embedders were measured on 20 pairs of questions with the same answer and 20 similar pairs with different answers. No similarity threshold separated them: with the model of Academy at 0.92, 2 of the 20 equivalent questions were found and 3 of the 20 others got the wrong answer. "Why can a transaction be reversed?" and "Why can't a transaction be reversed?" have a similarity of 0.96.
