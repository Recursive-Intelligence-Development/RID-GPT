"""Deterministic held-out next-token loss and perplexity evaluation."""

import math

from rid_v3.autograd import no_grad
from rid_v3.dtype import DType

from .loss import next_token_cross_entropy
from .model import GPTLanguageModel
from .tokenizer import ByteTokenizer
from .training import sample_batch, sample_batch_masked


def evaluate(model: GPTLanguageModel, text: str, *, batch_size=4, batches=8, seed=10_000, target_mask=None) -> float:
    """Return mean next-token cross-entropy over deterministic held-out batches."""
    if not isinstance(model, GPTLanguageModel):
        raise TypeError("model must be a GPTLanguageModel")
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if type(batches) is not int or batches <= 0:
        raise ValueError("batches must be a positive integer")
    token_ids = ByteTokenizer().encode(text)
    if len(token_ids) <= model.config.context_length:
        raise ValueError("validation corpus must contain more tokens than context_length")
    was_training = model.training
    model.eval()
    losses = []
    try:
        with no_grad():
            for index in range(batches):
                if target_mask is None:
                    inputs, targets = sample_batch(
                        token_ids, batch_size, model.config.context_length, seed=seed + index,
                    )
                    batch_mask = None
                else:
                    inputs, targets, batch_mask = sample_batch_masked(
                        token_ids, target_mask, batch_size, model.config.context_length,
                        seed=seed + index,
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
