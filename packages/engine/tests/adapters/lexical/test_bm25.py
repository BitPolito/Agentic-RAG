import math

import pytest
from agentic_rag.adapters.lexical.bm25 import BM25Index
from agentic_rag.errors import ConfigError
from agentic_rag.ports import LexicalIndex
from agentic_rag.testing.conformance import LexicalIndexConformance, make_chunk

NS, DOC = make_chunk("c1").namespace, make_chunk("c1").doc_id


class TestBM25Index(LexicalIndexConformance):
    @pytest.fixture
    def store(self) -> LexicalIndex:
        return BM25Index()


def found(index: BM25Index, query: str) -> list[str]:
    return [hit.chunk.id for hit in index.search(NS, query, 10)]


def index_of(*texts: str, synonyms: dict[str, list[str]] | None = None) -> BM25Index:
    """Index one document; chunk ids are the positions of the texts."""
    index = BM25Index(synonyms)
    index.replace(NS, DOC, [make_chunk(str(n), text) for n, text in enumerate(texts)])
    return index


FILLER = ("Blocks hold a header.", "Miners look for a nonce.", "Peers relay messages.")


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("Coins live in the UTXO set", "What is a UTXO?"),
        ("Every output (UTXO), once spent, disappears", "utxo"),
        ("Data goes after OP_RETURN.", "What does OP_RETURN do?"),
        ("Data goes after OP_RETURN.", "op return"),
        ("Wallets derive keys as in BIP-32, a standard", "Explain BIP-32!"),
        ("The scriptPubKey: a lock", "pub key"),
        ("Version 4.5, released later", "What changed in 4.5?"),
        ("The cap is 21,000,000.", "Why 21,000,000?"),
        ("Paying 12 sat/vB.", "How much is a sat/vB?"),
        ("La difficolt\u00e0, spiegata", "Cos'\u00e8 la difficolt\u00e0?"),
        ("Il valore dell\u2019UTXO", "utxo"),
        ("Keys\u2014unlike addresses\u2014stay secret", "keys?"),
        ("比特币使用私钥签名交易", "私钥"),
        ("ビットコインは秘密鍵で署名する", "秘密鍵"),
    ],
)
def test_search_ignores_punctuation_around_a_term(text: str, query: str) -> None:
    assert found(index_of(text, *FILLER), query)[0] == "0"


@pytest.mark.parametrize("query", ["4.6", "45", "21", "...", "UTXO"])
def test_search_does_not_match_other_numbers_or_words(query: str) -> None:
    assert found(index_of("Version 4.5 and 21,000,000 coins"), query) == []


def test_the_exact_name_beats_its_words() -> None:
    index = index_of("Return the op, then return again", "It uses OP_RETURN here", *FILLER)
    assert found(index, "OP_RETURN") == ["1", "0"]


def test_scores_follow_the_bm25_formula() -> None:
    second, first = index_of("a a b", "a", "c c").search(NS, "a", 5)
    # Three chunks of two words on average, two of which contain "a".
    rarity = math.log(1 + 1.5 / 2.5)
    assert (first.chunk.id, second.chunk.id) == ("0", "1")
    assert first.score == pytest.approx(rarity * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 3 / 2)))
    assert second.score == pytest.approx(rarity * 2.5 / (1 + 1.5 * (0.25 + 0.75 / 2)))


def test_a_word_found_in_every_chunk_still_matches() -> None:
    assert found(index_of("wallet"), "wallet") == ["0"]


def test_scores_after_updates_equal_those_of_a_new_index() -> None:
    updated = index_of("old words about a wallet", "seed")
    updated.replace(NS, "gone", [make_chunk("x", "wallet seed", doc_id="gone")])
    updated.replace(NS, DOC, [make_chunk("0", "wallet seed phrase"), make_chunk("1", "a seed")])
    updated.delete(NS, "gone")
    fresh = index_of("wallet seed phrase", "a seed")
    assert updated.search(NS, "wallet seed", 5) == fresh.search(NS, "wallet seed", 5)


def test_ties_do_not_depend_on_the_order_of_ingestion() -> None:
    orders = []
    for names in ("abc", "cab"):
        index = BM25Index()
        for name in names:
            index.replace(NS, name, [make_chunk(name, doc_id=name)])
        orders.append(found(index, "key"))
    assert orders == [["a", "b", "c"]] * 2


SYNONYMS = {
    "UTXO": ["unspent transaction output"],
    "k8s": ["Kubernetes"],
    "SHA-256": ["digest"],
    "caffe\u0300": ["espresso"],
}


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("An unspent amount", "utxo?"),
        ("Kubernetes schedules pods", "K8s"),
        ("A digest is short", "sha-256?"),
        ("An espresso, please", "caff\u00e8"),
    ],
)
def test_synonyms_of_the_caller_widen_the_query(text: str, query: str) -> None:
    assert found(index_of(text, *FILLER, synonyms=SYNONYMS), query) == ["0"]
    assert found(index_of(text, *FILLER), query) == []


def test_the_word_itself_beats_its_synonyms() -> None:
    index = index_of("unspent transaction output", "a utxo set", *FILLER, synonyms=SYNONYMS)
    assert found(index, "utxo") == ["1", "0"]


def test_a_synonym_does_not_lower_a_word_of_the_query() -> None:
    plain, wide = (index_of("output", "utxo", synonyms=s) for s in (None, SYNONYMS))
    query = "utxo output"
    assert wide.search(NS, query, 5) == plain.search(NS, query, 5)


@pytest.mark.parametrize("word", ["", "?", "proof of work"])
def test_a_synonym_key_that_can_never_match_is_rejected(word: str) -> None:
    with pytest.raises(ConfigError, match="one word"):
        BM25Index({word: ["pow"]})


def test_texts_queries_and_synonyms_go_through_the_same_tokenizer() -> None:
    def by_comma(text: str) -> list[str]:
        return text.casefold().split(",")

    index = BM25Index({"lost wallet": ["seed phrase,backup"]}, tokenizer=by_comma)
    texts = ["Lost wallet,keys", "lost keys", "seed phrase", "Backup"]
    index.replace(NS, DOC, [make_chunk(str(n), text) for n, text in enumerate(texts)])
    assert found(index, "lost wallet") == ["0", "2", "3"]
    assert found(index, "wallet") == []


@pytest.mark.parametrize("name", ["比特币", "P2P取引", "Web3钱包", "宮﨑"])
def test_a_name_in_chinese_or_japanese_can_be_a_synonym_key(name: str) -> None:
    index = index_of("Bitcoin has a limited supply", *FILLER, synonyms={name: ["bitcoin"]})
    assert found(index, f"{name}?") == ["0"]
