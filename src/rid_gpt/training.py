"""Deterministic next-token training with resumable Adam and instruction masks."""

import random

from rid_v3.autograd import backward
from rid_v3.dtype import DType
from rid_v3.optim import Adam

from .loss import next_token_cross_entropy
from .model import GPTLanguageModel
from .tokenizer import ByteTokenizer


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


def sample_batch_masked(token_ids, target_mask, batch_size, context_length, *, seed=0):
    """Sample only windows containing at least one supervised target token."""
    if len(token_ids) <= context_length:
        raise ValueError("training corpus must contain more tokens than context_length")
    if not isinstance(target_mask, (list, tuple)) or len(target_mask) != len(token_ids):
        raise ValueError("target_mask must match the token sequence length")
    if any(type(value) not in (bool, int) or value not in (False, True, 0, 1) for value in target_mask):
        raise ValueError("target_mask values must be booleans or zero/one")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    starts = [
        start for start in range(len(token_ids) - context_length)
        if any(target_mask[start + 1:start + context_length + 1])
    ]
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


def train(model: GPTLanguageModel, text: str, *, steps=100, batch_size=4,
          learning_rate=0.001, seed=0, log_every=10, validation_text=None,
          evaluation_batches=4, optimizer=None, start_step=0, checkpoint_callback=None,
          target_mask=None, validation_target_mask=None, metrics_callback=None):
    if not isinstance(model, GPTLanguageModel):
        raise TypeError("model must be a GPTLanguageModel")
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if type(steps) is not int or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if type(start_step) is not int or start_step < 0:
        raise ValueError("start_step must be a non-negative integer")
    if type(log_every) is not int or log_every <= 0:
        raise ValueError("log_every must be a positive integer")
    if validation_text is not None and not isinstance(validation_text, str):
        raise TypeError("validation_text must be a string or None")
    if validation_target_mask is not None and validation_text is None:
        raise ValueError("validation_target_mask requires validation_text")
    if validation_target_mask is not None and target_mask is None:
        raise ValueError("validation_target_mask requires a training target_mask")
    if type(evaluation_batches) is not int or evaluation_batches <= 0:
        raise ValueError("evaluation_batches must be a positive integer")
    if checkpoint_callback is not None and not callable(checkpoint_callback):
        raise TypeError("checkpoint_callback must be callable or None")
    if metrics_callback is not None and not callable(metrics_callback):
        raise TypeError("metrics_callback must be callable or None")
    tokenizer = ByteTokenizer()
    model.train(True)
    corpus = tokenizer.encode(text)
    if target_mask is None:
        sample_batch(corpus, batch_size, model.config.context_length, seed=seed)
    else:
        sample_batch_masked(
            corpus, target_mask, batch_size, model.config.context_length, seed=seed,
        )
    if validation_text is not None:
        validation_ids = tokenizer.encode(validation_text)
        if validation_target_mask is None:
            if len(validation_ids) <= model.config.context_length:
                raise ValueError("validation corpus must contain more tokens than context_length")
        else:
            sample_batch_masked(
                validation_ids, validation_target_mask, 1, model.config.context_length, seed=seed,
            )
    if optimizer is None:
        optimizer = Adam(model.parameters(), learning_rate=learning_rate)
    if type(optimizer) is not Adam or tuple(optimizer.parameters) != tuple(model.parameters()):
        raise ValueError("optimizer must be an Adam instance bound to this model's parameters")
    if optimizer.step_count != start_step:
        raise ValueError("optimizer step_count must equal start_step")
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
                seed=seed + global_step,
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
        validation_loss = None
        if completed == 1 or completed % log_every == 0 or local_step + 1 == steps:
            message = f"step {completed} train_loss={value:.6f}"
            if validation_text is not None:
                from .evaluation import evaluate
                validation_loss = evaluate(
                    model, validation_text, batch_size=batch_size,
                    batches=evaluation_batches, seed=seed + 10_000,
                    target_mask=validation_target_mask,
                )
                message += f" validation_loss={validation_loss:.6f}"
            print(message)
        if metrics_callback is not None:
            metrics_callback(
                completed, train_loss=value, validation_loss=validation_loss,
            )
        if checkpoint_callback is not None:
            checkpoint_callback(model, optimizer, completed)
    return history
