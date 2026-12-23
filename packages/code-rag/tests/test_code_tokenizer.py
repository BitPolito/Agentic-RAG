from pathlib import Path

import pytest
from agentic_rag.adapters.lexical.bm25 import BM25Index
from agentic_rag.adapters.lexical.json_index import JsonBM25Index
from agentic_rag.testing.conformance import make_chunk
from agentic_rag_code.tokenizer import tokenize_code

NS, DOC = make_chunk("c1").namespace, make_chunk("c1").doc_id


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("", []),
        ("_, (__) ... + - 'é'", ["é"]),
        ("send", ["send"]),
        ("max_retry_count", ["max_retry_count", "max", "retry", "count"]),
        ("maxRetryCount", ["maxretrycount", "max", "retry", "count"]),
        ("MAX_RETRY", ["max_retry", "max", "retry"]),
        # The underscores are part of the name.
        ("_send __init__", ["_send", "send", "__init__", "init"]),
        ("HTTPServer", ["httpserver", "http", "server"]),
        ("getURLById", ["geturlbyid", "get", "url", "by", "id"]),
        ("parse_HTTPUrl", ["parse_httpurl", "parse", "http", "url"]),
        ("URLs", ["urls"]),
        ("OAuth TKey", ["oauth", "tkey"]),
        ("utf8", ["utf8", "utf", "8"]),
        ("HTTP2Client", ["http2client", "http", "2", "client"]),
        ("layer_1", ["layer_1", "layer", "1"]),
        ("os.path.join", ["os.path.join", "os", "path", "join"]),
        ("self.httpClient", ["self.httpclient", "self", "httpclient", "http", "client"]),
        ("3.11", ["3.11", "3", "11"]),
        # Operators separate names, unlike hyphens and slashes in prose.
        ("width-height/2", ["width", "height", "2"]),
        ("f(a)[b].c", ["f", "a", "b", "c"]),
        ("caffe\u0300", ["caff\u00e8"]),
    ],
)
def test_tokens(text: str, tokens: list[str]) -> None:
    assert tokenize_code(text) == tokens


def search(index: BM25Index, query: str) -> list[str]:
    return [hit.chunk.id for hit in index.search(NS, query, 10)]


@pytest.mark.parametrize(
    ("name", "question"),
    [
        ("HTTP2Client", "the http 2 client"),
        ("parseUTF8Header", "parse a utf 8 header"),
        ("max_retry_count", "maximum: retry count"),
        ("os.path.join", "join a path"),
    ],
)
def test_a_name_is_found_by_its_words_and_best_by_itself(name: str, question: str) -> None:
    words = " ".join(tokenize_code(name)[1:])
    index = BM25Index(tokenizer=tokenize_code)
    texts = {"words": f"{words} {words}", "name": f"x = {name}(y)", "other": "def run(): pass"}
    index.replace(NS, DOC, [make_chunk(id_, text) for id_, text in texts.items()])

    assert "name" in search(index, question)
    assert search(index, name)[0] == "name"
    assert "other" not in search(index, question)


def test_a_private_name_is_not_the_public_one() -> None:
    index = BM25Index(tokenizer=tokenize_code)
    texts = {"public": "def send(self): ...", "private": "def _send(self): ..."}
    index.replace(NS, DOC, [make_chunk(id_, text) for id_, text in texts.items()])
    assert search(index, "_send")[0] == "private"


def test_an_index_saved_with_the_tokenizer_of_prose_is_read_with_this_one(tmp_path: Path) -> None:
    JsonBM25Index(tmp_path).replace(NS, DOC, [make_chunk("c1", "x = OAuth2Client()")])
    assert search(JsonBM25Index(tmp_path), "oauth client") == []
    assert search(JsonBM25Index(tmp_path, tokenizer=tokenize_code), "oauth client") == ["c1"]
