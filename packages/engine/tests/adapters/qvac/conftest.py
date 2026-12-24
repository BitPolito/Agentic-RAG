"""A worker on a local port that answers as each test decides, and checks every request."""

import json
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from typing import Any

import pytest
from jsonschema import Draft202012Validator, ValidationError
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

CONTRACT = json.loads(
    (Path(__file__).parents[5] / "services/qvac-worker/contract/openapi.json").read_text()
)
Json = dict[str, Any]


def check(schema: str, value: Any) -> Any:
    """Return the value if it follows a schema of the contract."""
    Draft202012Validator({**CONTRACT, "$ref": f"#/components/schemas/{schema}"}).validate(value)
    return value


def error(code: str) -> Json:
    return {"code": code, "message": f"about {code}"}


def say(*texts: str, stop: str = "complete") -> list[Json]:
    """Return the events of a whole answer."""
    return [
        *({"type": "text", "text": text} for text in texts),
        {"type": "done", "stop_reason": stop},
    ]


class FakeWorker:
    """Set the attributes to choose the answers."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, Json]] = []
        self.embedding: Json = {"status": "ready", "dimension": 2, "max_tokens": 512}
        self.refusal: tuple[int, str] | None = None
        self.generate: Callable[[Json], list[Json]] = lambda body: say("An ", "answer")
        self.connections_closed = 0
        self.raw: bytes | None = None
        self.health: Json | None = None
        self.embed_seconds = 0.0
        self.embedding_queue = Lock()
        self.failures: list[Exception] = []
        worker = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def send(self, status: int, body: bytes) -> None:
                self.send_response(status)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if worker.health is not None:
                    self.send(400, json.dumps(worker.health).encode())
                    return
                models = {"embedding": worker.embedding, "llm": {"status": "loading"}}
                self.send(503, json.dumps(check("Health", {"models": models})).encode())

            def do_POST(self) -> None:
                assert self.headers["Content-Type"] == "application/json"
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                name = {"/v1/embed": "EmbedRequest", "/v1/generate": "GenerateRequest"}[self.path]
                try:
                    worker.requests.append((self.path, check(name, body)))
                except ValidationError as failure:
                    worker.failures.append(failure)
                    raise
                if worker.raw is not None:
                    self.send(200, worker.raw)
                elif worker.refusal:
                    status, code = worker.refusal
                    self.send(
                        status, json.dumps(check("ErrorResponse", {"error": error(code)})).encode()
                    )
                elif self.path == "/v1/embed":
                    with worker.embedding_queue:
                        time.sleep(worker.embed_seconds)
                    vectors = [[len(text), hash(text) % 97] for text in body["texts"]]
                    self.send(
                        200, json.dumps(check("EmbedResponse", {"vectors": vectors})).encode()
                    )
                else:
                    self.send(200, b"")
                    try:
                        for event in worker.generate(body):
                            # The real worker writes characters such as U+2028 as they are.
                            line = json.dumps(check("GenerateEvent", event), ensure_ascii=False)
                            self.wfile.write(line.encode() + b"\n")
                    except OSError:
                        worker.connections_closed += 1

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        Thread(target=self._server.serve_forever, args=(0.01,), daemon=True).start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def worker() -> Iterator[FakeWorker]:
    fake = FakeWorker()
    yield fake
    fake.stop()
    # The client only sees a lost connection.
    assert fake.failures == []


@pytest.fixture
def stopped_url(worker: FakeWorker) -> str:
    """Return the address of a worker that has just stopped."""
    other = FakeWorker()
    other.stop()
    return other.url


@pytest.fixture(scope="session")
def tokenizer_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a tokenizer that makes one token of each word, and truncates and pads by default."""
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    tokenizer.enable_truncation(5)
    tokenizer.enable_padding(length=4)
    path = tmp_path_factory.mktemp("tokenizer") / "tokenizer.json"
    tokenizer.save(str(path))
    return path
