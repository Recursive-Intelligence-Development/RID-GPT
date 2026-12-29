"""Validated configuration for a compact decoder-only language model."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 256
    context_length: int = 64
    model_dim: int = 64
    heads: int = 4
    layers: int = 2
    feedforward_dim: int = 128
    dropout: float = 0.0
    seed: int = 17
    memory_limit_bytes: int = 256 * 1024 * 1024

    def __post_init__(self):
        for name in ("vocab_size", "context_length", "model_dim", "heads",
                     "layers", "feedforward_dim", "memory_limit_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.vocab_size != 256:
            raise ValueError("vocab_size must be 256 for the fixed UTF-8 byte tokenizer")
        if self.model_dim % self.heads:
            raise ValueError("heads must divide model_dim")
        if self.feedforward_dim < self.model_dim:
            raise ValueError("feedforward_dim must be at least model_dim")
        if type(self.seed) is not int:
            raise TypeError("seed must be an integer")
        if type(self.dropout) not in (int, float) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        return cls(**values)
