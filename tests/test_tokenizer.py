from rid_gpt.tokenizer import ByteTokenizer


def test_utf8_round_trip():
    tokenizer = ByteTokenizer()
    text = "RID learns. കേരളം 🧠"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_empty_round_trip():
    tokenizer = ByteTokenizer()
    assert tokenizer.decode(tokenizer.encode("")) == ""
