import pytest
from agentic_rag.adapters.lexical.tokenizer import tokenize


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("", []),
        (" \n…?! -- __ + #", []),
        ("Wallet seed", ["wallet", "seed"]),
        # A name is kept whole, and its words are added.
        ("OP_RETURN", ["op_return", "op", "return"]),
        ("BIP-32", ["bip-32", "bip", "32"]),
        ("scriptPubKey", ["scriptpubkey", "script", "pub", "key"]),
        ("HTTPServer", ["httpserver", "http", "server"]),
        ("OP_CheckSig", ["op_checksig", "op", "check", "sig"]),
        ("node.js", ["node.js", "node", "js"]),
        ("AT&T", ["at&t", "at", "t"]),
        ("C++ and C#", ["c++", "c", "and", "c#", "c"]),
        ("block_height++", ["block_height++", "block_height", "block", "height"]),
        # Words joined without a space are still names of their own.
        ("OP_RETURN/OP_DUP", ["op_return/op_dup", "op_return", "op", "return", "op_dup", "dup"]),
        ("C/C++", ["c/c++", "c", "c++"]),
        # Acronyms and their plurals are not CamelCase.
        ("UTXOs P2PKH SHA256", ["utxos", "p2pkh", "sha256"]),
        # Numbers stay whole.
        ("4.5 21,000,000", ["4.5", "21,000,000"]),
        ("python-3.11", ["python-3.11", "python", "3.11"]),
        ("dell\u2019UTXO it's", ["dell", "utxo", "it", "s"]),
    ],
)
def test_tokens(text: str, tokens: list[str]) -> None:
    assert tokenize(text) == tokens


@pytest.mark.parametrize("name", ["OP_RETURN", "C++", "C#", "BIP-32", "4.5", "wallet", "sat/vB"])
@pytest.mark.parametrize(
    "written",
    [
        "{}.",
        "{},",
        "({})",
        "{}?",
        "{}!",
        '"{}"',
        "{}:",
        "\u201c{}\u201d",
        "{}\u2014",
        "**{}**",
        "_{}_",
    ],
)
def test_punctuation_next_to_a_word_changes_nothing(name: str, written: str) -> None:
    assert tokenize(written.format(name)) == tokenize(name)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("velocita\u0300", "velocit\u00e0"),  # PDFs may split letter and accent
        ("\ufb01eld", "field"),  # or join two letters
        ("\uff2f\uff30\uff3f\uff32\uff25\uff34\uff35\uff32\uff2e", "OP_RETURN"),  # full-width
        ("STRASSE", "stra\u00dfe"),
        ("\u041a\u041b\u042e\u0427", "\u043a\u043b\u044e\u0447"),
    ],
)
def test_the_same_word_in_another_encoding_or_case(left: str, right: str) -> None:
    assert tokenize(left) == tokenize(right) != []
