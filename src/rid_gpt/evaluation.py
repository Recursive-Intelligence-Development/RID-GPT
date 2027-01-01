"""Deterministic held-out next-token loss and perplexity evaluation."""

import math

from rid_v3.autograd import no_grad
from rid_v3.dtype import DType

from .loss import next_token_cross_entropy
from .model import GPTLanguageModel
from .training import _masked_window_starts, sample_batch, sample_batch_masked


def evaluate(
    model: GPTLanguageModel,
    text: str | None = None,
    *,
    token_ids=None,
    target_mask=None,
    batch_size=4,
    batches=8,
    seed=10_000,
) -> float:
    """Return mean held-out loss, optionally over assistant targets only."""
    if not isinstance(model, GPTLanguageModel):
        raise TypeError("model must be a GPTLanguageModel")
    if token_ids is None:
        if not isinstance(text, str):
            raise TypeError("text must be a string when token_ids are not supplied")
        tokens = model.tokenizer.encode(text)
    else:
        if not isinstance(token_ids, (list, tuple)) or not token_ids:
            raise ValueError("token_ids must be a non-empty sequence")
        tokens = list(token_ids)
        if any(type(item) is not int or not 0 <= item < model.config.vocab_size for item in tokens):
            raise ValueError("token_ids contain an ID outside the model vocabulary")
    if target_mask is not None:
        if not isinstance(target_mask, (list, tuple)) or len(target_mask) != len(tokens):
            raise ValueError("target_mask must contain one boolean per token")
        if any(type(value) not in (bool, int) or value not in (False, True, 0, 1) for value in target_mask):
            raise ValueError("target_mask values must be booleans or zero/one")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if type(batches) is not int or batches <= 0:
        raise ValueError("batches must be a positive integer")
    if target_mask is None and len(tokens) <= model.config.context_length:
        raise ValueError("validation corpus must contain more tokens than context_length")
    valid_starts = (
        _masked_window_starts(tokens, target_mask, model.config.context_length)
        if target_mask is not None else None
    )

    was_training = model.training
    model.eval()
    losses = []
    try:
        with no_grad():
            for index in range(batches):
                if target_mask is None:
                    inputs, targets = sample_batch(
                        tokens, batch_size, model.config.context_length, seed=seed + index,
                    )
                    batch_mask = None
                else:
                    inputs, targets, batch_mask = sample_batch_masked(
                        tokens, target_mask, batch_size, model.config.context_length,
                        seed=seed + index, valid_starts=valid_starts,
                    )
                x = model.engine.tensor(
                    inputs, (batch_size, model.config.context_length), dtype=DType.INT64,
                )
                y = model.engine.tensor(
                    targets, (batch_size, model.config.context_length), dtype=DType.INT64,
                )
                loss = next_token_cross_entropy(model(x), y, batch_mask)
                losses.append(float(loss.to_flat_list()[0]))
    finally:
        model.train(was_training)
    return sum(losses) / len(losses)


def perplexity(loss: float) -> float:
    """Convert mean cross-entropy to perplexity, guarding exponential overflow."""
    if type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0:
        raise ValueError("loss must be a finite non-negative number")
    try:
        return math.exp(loss)
    except OverflowError:
        return math.inf
