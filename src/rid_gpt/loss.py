"""Next-token cross-entropy loss expressed entirely with RID tensor operations."""

from rid_v3.dtype import DType
from rid_v3.ops import mean, multiply, sum as tensor_sum
from rid_v3.tensor import Tensor
from rid_v3.transformer import LogSoftmax


def next_token_cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    if not isinstance(logits, Tensor) or not isinstance(targets, Tensor):
        raise TypeError("logits and targets must be RID tensors")
    if logits.rank != 3 or targets.rank != 2:
        raise ValueError("expected logits (batch, sequence, vocab) and targets (batch, sequence)")
    if logits.shape[:2] != targets.shape:
        raise ValueError("target shape must match logits batch and sequence dimensions")
    if targets.engine is not logits.engine or targets.dtype not in (DType.INT32, DType.INT64):
        raise ValueError("targets must be integer tensors on the logits TensorEngine")
    batch, sequence, vocab = logits.shape
    ids = targets.to_flat_list()
    if any(type(item) is not int or not 0 <= item < vocab for item in ids):
        raise ValueError("target token ID is outside logits vocabulary")
    one_hot = [0.0] * (batch * sequence * vocab)
    for row, token_id in enumerate(ids):
        one_hot[row * vocab + token_id] = 1.0
    target_mask = Tensor.from_flat(
        one_hot, (batch, sequence, vocab), engine=logits.engine, dtype=logits.dtype,
    )
    selected = tensor_sum(multiply(LogSoftmax()(logits), target_mask), axis=-1)
    return multiply(mean(selected), Tensor.from_flat([-1.0], (), engine=logits.engine, dtype=logits.dtype))
