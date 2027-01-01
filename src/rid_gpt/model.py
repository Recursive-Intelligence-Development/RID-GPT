"""Decoder-only Transformer language model implemented with RIDPy primitives."""

from rid_v3.dtype import DType
from rid_v3.nn import Linear, Module
from rid_v3.tensor import Tensor, TensorEngine
from rid_v3.transformer import Embedding, PositionalEncoding, TransformerEncoder

from .config import GPTConfig
from .tokenizer import ByteTokenizer


class GPTLanguageModel(Module):
    def __init__(self, config: GPTConfig, *, tokenizer=None):
        super().__init__()
        if not isinstance(config, GPTConfig):
            raise TypeError("config must be a GPTConfig")
        self.tokenizer = tokenizer if tokenizer is not None else ByteTokenizer()
        if not hasattr(self.tokenizer, "encode") or not hasattr(self.tokenizer, "decode"):
            raise TypeError("tokenizer must provide encode and decode methods")
        if self.tokenizer.vocab_size != config.vocab_size:
            raise ValueError("tokenizer vocabulary size must match model configuration")
        self.config = config
        self.engine = TensorEngine(config.memory_limit_bytes)
        self.token_embedding = Embedding(
            config.vocab_size, config.model_dim, engine=self.engine,
            seed=config.seed, dtype=DType.FLOAT64,
        )
        self.position_embedding = PositionalEncoding(
            config.context_length, config.model_dim, engine=self.engine,
            dtype=DType.FLOAT64,
        )
        self.transformer = TransformerEncoder(
            config.layers, config.model_dim, config.heads, engine=self.engine,
            seed=config.seed + 1000, feedforward_dim=config.feedforward_dim,
            dropout=config.dropout,
        )
        self.language_head = Linear(
            config.model_dim, config.vocab_size, engine=self.engine,
            seed=config.seed + 2000,
        )

    def forward(self, token_ids):
        if not isinstance(token_ids, Tensor):
            raise TypeError("token_ids must be a RID Tensor")
        if token_ids.engine is not self.engine or token_ids.dtype is not DType.INT64:
            raise ValueError("token_ids must be an INT64 Tensor on this model's engine")
        if token_ids.rank != 2 or token_ids.shape[1] > self.config.context_length:
            raise ValueError("token_ids must have shape (batch, sequence) within context_length")
        if token_ids.shape[1] == 0:
            raise ValueError("token sequence cannot be empty")
        hidden = self.token_embedding(token_ids)
        hidden = self.position_embedding(hidden)
        hidden = self.transformer(hidden, is_causal=True)
        return self.language_head(hidden)

    def token_tensor(self, token_ids):
        values = list(token_ids)
        if not values:
            raise ValueError("token_ids cannot be empty")
        return self.engine.tensor(values, (1, len(values)), dtype=DType.INT64)
