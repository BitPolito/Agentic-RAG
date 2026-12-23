"""Parser that runs another one in a separate process, with limits (ADR-0011)."""

import faulthandler
import multiprocessing
import os
import pickle
import sys
from contextlib import suppress
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Thread

from agentic_rag.ingest.parsers.base import Parser, UnreadableDocument
from agentic_rag.types import Document


@dataclass(frozen=True)
class ProcessParser:
    """Parses each file in a new process, and ends it when it reaches a limit.

    This limits resources and is no sandbox: the process has the user, the files and the network
    of the application. A script that uses it needs the `if __name__ == "__main__"` guard, because
    the new process imports the script again.

    Attributes:
        parser: Has to be picklable. Its errors arrive with the same type and message.
        timeout_seconds: Time for one file, with the start of the process, which takes about a
            second.
        max_memory_mb: Address space of the process, with its libraries, which is more than the
            memory in use. Only on Linux. None sets no limit.

    Raises:
        ValueError: If the parser is not picklable, a limit is not positive, or this system has
            no limit of memory.
    """

    parser: Parser
    timeout_seconds: float
    max_memory_mb: int | None = None

    def __post_init__(self) -> None:
        """Check the arguments."""
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_memory_mb is not None:
            if self.max_memory_mb <= 0:
                raise ValueError("max_memory_mb must be positive")
            if sys.platform != "linux":
                raise ValueError(f"max_memory_mb works only on Linux, not on {sys.platform}")
        try:
            pickle.dumps(self.parser)
        except Exception as error:  # pickle raises several unrelated types
            raise ValueError(f"the parser has to be picklable: {error}") from error

    def parse(self, path: Path) -> Document:
        """Parse a file. See `Parser.parse`.

        Raises:
            UnreadableDocument: Also if a limit is reached, or the process ends without a result.
        """
        request = pickle.dumps((self.parser, path))
        ours, theirs = multiprocessing.Pipe()
        process = multiprocessing.get_context("spawn").Process(
            target=_answer, args=(theirs, self.timeout_seconds, self.max_memory_mb), daemon=True
        )
        replies: list[bytes] = []
        # Sending and receiving can block half way, so a thread does both and this one can leave.
        exchange = Thread(target=_exchange, args=(ours, request, replies), daemon=True)
        process.start()
        try:
            theirs.close()  # or the end of the process would not end the exchange
            exchange.start()
            exchange.join(self.timeout_seconds)
            timed_out = exchange.is_alive()
        finally:
            process.kill()
            process.join()

        if not replies:
            raise UnreadableDocument(
                f"{path.name}: parsing took more than the {self.timeout_seconds} seconds allowed"
                if timed_out
                else f"{path.name}: the process that parsed the file ended without a result"
            )
        result: Document | Exception = pickle.loads(replies[0])
        if isinstance(result, MemoryError) and self.max_memory_mb is not None:
            raise UnreadableDocument(
                f"{path.name}: parsing needs more than the {self.max_memory_mb} MB allowed"
            )
        if isinstance(result, Exception):
            raise result
        return result


def _exchange(connection: Connection, request: bytes, replies: list[bytes]) -> None:
    """Send the request and wait for the reply. A process that ends early gives none."""
    with connection, suppress(EOFError, OSError):
        connection.send_bytes(request)
        replies.append(connection.recv_bytes())


def _answer(connection: Connection, timeout_seconds: float, max_memory_mb: int | None) -> None:
    """Parse one file in the new process, and send the document or the error."""
    # If the application is killed, nobody else ends this process. This works in any C code too.
    quiet = os.open(os.devnull, os.O_WRONLY)
    faulthandler.dump_traceback_later(timeout_seconds, exit=True, file=quiet)
    request = connection.recv_bytes()
    try:
        parser, path = pickle.loads(request)
        if max_memory_mb is not None:
            # After the imports of the parser, whose failure would not be the fault of the file.
            import resource  # Windows does not have it

            limit = max_memory_mb * 1_000_000
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        reply = pickle.dumps(parser.parse(path))
    except Exception as error:
        try:
            reply = pickle.dumps(error)
            pickle.loads(reply)  # some errors fail only here
        except Exception:
            reply = pickle.dumps(RuntimeError(f"{type(error).__name__}: {error}"))
    connection.send_bytes(reply)
