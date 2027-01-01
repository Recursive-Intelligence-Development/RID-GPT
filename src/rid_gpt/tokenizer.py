"""Deterministic UTF-8 byte and byte-fallback BPE tokenizers."""

from __future__ import annotations

import hashlib
import json
from collections import Counter


class ByteTokenizer:
    """Fixed UTF-8 byte tokenizer retained for legacy checkpoint compatibility."""

    vocab_size = 256
    algorithm = "utf8-byte-v1"

    def encode_with_offsets(self, text: str):
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        raw = text.encode("utf-8")
        return list(raw), [(index, index + 1) for index in range(len(raw))]

    def encode(self, text: str) -> list[int]:
        return self.encode_with_offsets(text)[0]

    def decode(self, token_ids) -> str:
        values = []
        for token_id in token_ids:
            if type(token_id) is not int or not 0 <= token_id < self.vocab_size:
                raise ValueError("token IDs must be integers in [0, 255]")
            values.append(token_id)
        return bytes(values).decode("utf-8", errors="replace")

    def to_dict(self):
        return {"format": self.algorithm, "vocab_size": self.vocab_size}

    @property
    def fingerprint(self):
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class BPETokenizer:
    """Dependency-free byte-fallback BPE with deterministic merge ordering.

    The first 256 IDs are raw bytes. Each learned merge appends one token whose
    byte payload is the concatenation of its two parent token payloads.
    """

    algorithm = "rid-gpt-byte-fallback-bpe-v1"

    def __init__(self, merges=()):
        self.merges = tuple((int(left), int(right)) for left, right in merges)
        self._token_bytes = [bytes([value]) for value in range(256)]
        for expected_id, (left, right) in enumerate(self.merges, start=256):
            if type(left) is not int or type(right) is not int:
                raise ValueError("BPE merge IDs must be integers")
            if left < 0 or right < 0 or left >= expected_id or right >= expected_id:
                raise ValueError("BPE merge must reference previously defined tokens")
            self._token_bytes.append(self._token_bytes[left] + self._token_bytes[right])
        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}

    @property
    def vocab_size(self):
        return 256 + len(self.merges)

    @classmethod
    def train(cls, text: str, *, vocab_size=1024, min_frequency=2):
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if type(vocab_size) is not int or vocab_size < 256:
            raise ValueError("vocab_size must be an integer of at least 256")
        if type(min_frequency) is not int or min_frequency < 2:
            raise ValueError("min_frequency must be an integer of at least 2")
        sequence = list(text.encode("utf-8"))
        merges = []
        while 256 + len(merges) < vocab_size and len(sequence) > 1:
            counts = Counter(zip(sequence, sequence[1:]))
            if not counts:
                break
            best_count = max(counts.values())
            if best_count < min_frequency:
                break
            best_pair = min(pair for pair, count in counts.items() if count == best_count)
            new_id = 256 + len(merges)
            merged = []
            index = 0
            while index < len(sequence):
                if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == best_pair:
                    merged.append(new_id)
                    index += 2
                else:
                    merged.append(sequence[index])
                    index += 1
            sequence = merged
            merges.append(best_pair)
        return cls(merges)

    def encode_with_offsets(self, text: str):
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        raw = text.encode("utf-8")
        sequence = [(value, index, index + 1) for index, value in enumerate(raw)]
        for left, right in self.merges:
            merged_id = 256 + self._merge_ranks[(left, right)]
            output = []
            index = 0
            while index < len(sequence):
                if index + 1 < len(sequence) and sequence[index][0] == left and sequence[index + 1][0] == right:
                    output.append((merged_id, sequence[index][1], sequence[index + 1][2]))
                    index += 2
                else:
                    output.append(sequence[index])
                    index += 1
            sequence = output
        return [item[0] for item in sequence], [(item[1], item[2]) for item in sequence]

    def encode(self, text: str) -> list[int]:
        return self.encode_with_offsets(text)[0]

    def decode(self, token_ids) -> str:
        chunks = []
        for token_id in token_ids:
            if type(token_id) is not int or not 0 <= token_id < self.vocab_size:
                raise ValueError(f"token IDs must be integers in [0, {self.vocab_size - 1}]")
            chunks.append(self._token_bytes[token_id])
        return b"".join(chunks).decode("utf-8", errors="replace")

    def to_dict(self):
        return {
            "format": self.algorithm,
            "vocab_size": self.vocab_size,
            "merges": [list(pair) for pair in self.merges],
        }

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict) or payload.get("format") != cls.algorithm:
            raise ValueError("unsupported BPE tokenizer format")
        merges = payload.get("merges")
        if not isinstance(merges, list):
            raise ValueError("BPE tokenizer merges must be a list")
        tokenizer = cls(merges)
        if payload.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError("BPE tokenizer vocabulary size does not match merge table")
        return tokenizer

    @property
    def fingerprint(self):
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def tokenizer_from_dict(payload):
    if not isinstance(payload, dict):
        raise ValueError("tokenizer payload must be an object")
    if payload.get("format") == ByteTokenizer.algorithm:
        if payload.get("vocab_size") != 256:
            raise ValueError("invalid byte tokenizer vocabulary size")
        return ByteTokenizer()
    if payload.get("format") == BPETokenizer.algorithm:
        return BPETokenizer.from_dict(payload)
    raise ValueError("unsupported tokenizer format")
