"""Next-token cross-entropy with optional assistant-only target masking."""

from rid_v3.dtype import DType
from rid_v3.ops import mean, multiply, sum as tensor_sum
from rid_v3.tensor import Tensor
from rid_v3.transformer import LogSoftmax


def next_token_cross_entropy(logits: Tensor, targets: Tensor, target_mask=None) -> Tensor:
    """Compute next-token cross-entropy; masked positions contribute zero loss/gradient."""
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
    target_tensor = Tensor.from_flat(
        one_hot, (batch, sequence, vocab), engine=logits.engine, dtype=logits.dtype,
    )
    selected = tensor_sum(multiply(LogSoftmax()(logits), target_tensor), axis=-1)
    if target_mask is None:
        return multiply(
            mean(selected),
            Tensor.from_flat([-1.0], (), engine=logits.engine, dtype=logits.dtype),
        )
    if not isinstance(target_mask, (list, tuple)) or len(target_mask) != batch * sequence:
        raise ValueError("target_mask must contain one boolean per target token")
    if any(type(value) not in (bool, int) or value not in (False, True, 0, 1) for value in target_mask):
        raise ValueError("target_mask values must be booleans or zero/one")
    count = sum(bool(value) for value in target_mask)
    if count == 0:
        raise ValueError("target_mask must select at least one target token")
    weights = Tensor.from_flat(
        [1.0 if value else 0.0 for value in target_mask],
        (batch, sequence), engine=logits.engine, dtype=logits.dtype,
    )
    weighted = tensor_sum(multiply(selected, weights))
    return multiply(
        weighted,
        Tensor.from_flat([-1.0 / count], (), engine=logits.engine, dtype=logits.dtype),
    )
