"""Deterministic next-token training with BPE token IDs and assistant-only masks."""

import random

from rid_v3.autograd import backward
from rid_v3.dtype import DType
from rid_v3.optim import Adam

from .loss import next_token_cross_entropy
from .model import GPTLanguageModel


def _validate_mask(target_mask, token_count, name):
    if target_mask is None:
        return
    if not isinstance(target_mask, (list, tuple)) or len(target_mask) != token_count:
        raise ValueError(f"{name} must contain one boolean per token")
    if any(type(value) not in (bool, int) or value not in (False, True, 0, 1) for value in target_mask):
        raise ValueError(f"{name} values must be booleans or zero/one")


def sample_batch(token_ids, batch_size, context_length, *, seed=0):
    if len(token_ids) <= context_length:
        raise ValueError("training corpus must contain more tokens than context_length")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    rng = random.Random(seed)
    inputs, targets = [], []
    for _ in range(batch_size):
        start = rng.randrange(0, len(token_ids) - context_length)
        inputs.extend(token_ids[start:start + context_length])
        targets.extend(token_ids[start + 1:start + context_length + 1])
    return inputs, targets


def _masked_window_starts(token_ids, target_mask, context_length):
    if len(token_ids) <= context_length:
        raise ValueError("training corpus must contain more tokens than context_length")
    _validate_mask(target_mask, len(token_ids), "target_mask")
    prefix = [0]
    for value in target_mask:
        prefix.append(prefix[-1] + bool(value))
    starts = tuple(
        start for start in range(len(token_ids) - context_length)
        if prefix[start + context_length + 1] - prefix[start + 1] > 0
    )
    if not starts:
        raise ValueError("target_mask contains no supervised target window")
    return starts


def sample_batch_masked(
    token_ids, target_mask, batch_size, context_length, *, seed=0, valid_starts=None,
):
    """Sample windows containing supervised targets and return their aligned mask."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    starts = (
        _masked_window_starts(token_ids, target_mask, context_length)
        if valid_starts is None else valid_starts
    )
    if not starts:
        raise ValueError("target_mask contains no supervised target window")
    rng = random.Random(seed)
    inputs, targets, masks = [], [], []
    for _ in range(batch_size):
        start = starts[rng.randrange(len(starts))]
        inputs.extend(token_ids[start:start + context_length])
        targets.extend(token_ids[start + 1:start + context_length + 1])
        masks.extend(bool(value) for value in target_mask[start + 1:start + context_length + 1])
    return inputs, targets, masks


def train(
    model: GPTLanguageModel,
    text: str | None = None,
    *,
    token_ids=None,
    target_mask=None,
    steps=100,
    batch_size=4,
    learning_rate=0.001,
    seed=0,
    log_every=10,
    validation_text=None,
    validation_token_ids=None,
    validation_target_mask=None,
    evaluation_batches=4,
    optimizer=None,
    start_step=0,
):
    """Train on text or pre-tokenized sequences with optional assistant-only supervision."""
    if not isinstance(model, GPTLanguageModel):
        raise TypeError("model must be a GPTLanguageModel")
    if type(steps) is not int or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if type(start_step) is not int or start_step < 0:
        raise ValueError("start_step must be a non-negative integer")
    if type(log_every) is not int or log_every <= 0:
        raise ValueError("log_every must be a positive integer")
    if validation_text is not None and not isinstance(validation_text, str):
        raise TypeError("validation_text must be a string or None")
    if validation_token_ids is not None and validation_text is not None:
        raise ValueError("provide validation_text or validation_token_ids, not both")
    if validation_target_mask is not None and validation_token_ids is None:
        raise ValueError("validation_target_mask requires validation_token_ids")
    if type(evaluation_batches) is not int or evaluation_batches <= 0:
        raise ValueError("evaluation_batches must be a positive integer")

    tokenizer = model.tokenizer
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("model tokenizer vocabulary does not match model configuration")
    if token_ids is None:
        if not isinstance(text, str):
            raise TypeError("text must be a string when token_ids are not supplied")
        corpus = tokenizer.encode(text)
    else:
        if not isinstance(token_ids, (list, tuple)) or not token_ids:
            raise ValueError("token_ids must be a non-empty sequence")
        corpus = list(token_ids)
        if any(type(item) is not int or not 0 <= item < tokenizer.vocab_size for item in corpus):
            raise ValueError("token_ids contain an ID outside the model vocabulary")
    _validate_mask(target_mask, len(corpus), "target_mask")

    if validation_token_ids is None:
        validation_corpus = tokenizer.encode(validation_text) if validation_text is not None else None
    else:
        if not isinstance(validation_token_ids, (list, tuple)) or not validation_token_ids:
            raise ValueError("validation_token_ids must be a non-empty sequence")
        validation_corpus = list(validation_token_ids)
        if any(type(item) is not int or not 0 <= item < tokenizer.vocab_size for item in validation_corpus):
            raise ValueError("validation_token_ids contain an ID outside the model vocabulary")
    if validation_corpus is not None:
        _validate_mask(validation_target_mask, len(validation_corpus), "validation_target_mask")

    training_starts = None
    if target_mask is None:
        sample_batch(corpus, batch_size, model.config.context_length, seed=seed)
    else:
        training_starts = _masked_window_starts(
            corpus, target_mask, model.config.context_length,
        )
        sample_batch_masked(
            corpus, target_mask, batch_size, model.config.context_length,
            seed=seed, valid_starts=training_starts,
        )
    validation_starts = None
    if validation_corpus is not None:
        if validation_target_mask is None:
            if len(validation_corpus) <= model.config.context_length:
                raise ValueError("validation corpus must contain more tokens than context_length")
        else:
            validation_starts = _masked_window_starts(
                validation_corpus, validation_target_mask, model.config.context_length,
            )

    if optimizer is None:
        optimizer = Adam(model.parameters(), learning_rate=learning_rate)
    elif not isinstance(optimizer, Adam) or len(optimizer.parameters) != len(model.parameters()):
        raise ValueError("optimizer must be an Adam instance for this model")
    if any(a is not b for a, b in zip(optimizer.parameters, model.parameters(), strict=True)):
        raise ValueError("optimizer parameters do not belong to this model")
    if optimizer.step_count != start_step:
        raise ValueError("start_step must equal the restored optimizer step count")

    model.train(True)
    history = []
    for local_step in range(steps):
        global_step = start_step + local_step
        if target_mask is None:
            inputs, targets = sample_batch(
                corpus, batch_size, model.config.context_length, seed=seed + global_step,
            )
            batch_mask = None
        else:
            inputs, targets, batch_mask = sample_batch_masked(
                corpus, target_mask, batch_size, model.config.context_length,
                seed=seed + global_step, valid_starts=training_starts,
            )
        x = model.engine.tensor(inputs, (batch_size, model.config.context_length), dtype=DType.INT64)
        y = model.engine.tensor(targets, (batch_size, model.config.context_length), dtype=DType.INT64)
        optimizer.zero_grad()
        loss = next_token_cross_entropy(model(x), y, batch_mask)
        backward(loss)
        optimizer.step()
        value = float(loss.to_flat_list()[0])
        history.append(value)
        completed = global_step + 1
        if completed == 1 or completed % log_every == 0 or local_step + 1 == steps:
            message = f"step {completed} train_loss={value:.6f}"
            if validation_corpus is not None:
                from .evaluation import evaluate
                validation_loss = evaluate(
                    model,
                    validation_text,
                    token_ids=validation_corpus,
                    target_mask=validation_target_mask,
                    batch_size=batch_size,
                    batches=evaluation_batches,
                    seed=seed + 10_000,
                )
                message += f" validation_loss={validation_loss:.6f}"
            print(message)
    return history, optimizer
