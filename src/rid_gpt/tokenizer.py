"""Deterministic UTF-8 byte tokenizer with a fixed 256-token vocabulary."""


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return list(text.encode("utf-8"))

    def decode(self, token_ids) -> str:
        values = []
        for token_id in token_ids:
            if type(token_id) is not int or not 0 <= token_id < self.vocab_size:
                raise ValueError("token IDs must be integers in [0, 255]")
            values.append(token_id)
        return bytes(values).decode("utf-8", errors="replace")
