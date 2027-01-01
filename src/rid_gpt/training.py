"""Deterministic next-token training with resumable optimizer state."""

import random
import time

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


def train(model: GPTLanguageModel, text: str, *, steps=100, batch_size=4,
          learning_rate=0.001, seed=0, log_every=10, validation_text=None,
          evaluation_batches=4, optimizer=None, start_step=0):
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
    if type(evaluation_batches) is not int or evaluation_batches <= 0:
        raise ValueError("evaluation_batches must be a positive integer")
    if optimizer is None:
        optimizer = Adam(model.parameters(), learning_rate=learning_rate)
    elif not isinstance(optimizer, Adam) or len(optimizer.parameters) != len(model.parameters()):
        raise ValueError("optimizer must be an Adam instance for this model")
    if any(a is not b for a, b in zip(optimizer.parameters, model.parameters(), strict=True)):
        raise ValueError("optimizer parameters do not belong to this model")
    if optimizer.step_count != start_step:
        raise ValueError("start_step must equal the restored optimizer step count")

    tokenizer = ByteTokenizer()
    corpus = tokenizer.encode(text)
    sample_batch(corpus, batch_size, model.config.context_length, seed=seed)
    if validation_text is not None and len(tokenizer.encode(validation_text)) <= model.config.context_length:
        raise ValueError("validation corpus must contain more tokens than context_length")

    model.train(True)
    history = []
    training_started = time.perf_counter()
    for local_step in range(steps):
        global_step = start_step + local_step
        inputs, targets = sample_batch(
            corpus, batch_size, model.config.context_length, seed=seed + global_step,
        )
        x = model.engine.tensor(inputs, (batch_size, model.config.context_length), dtype=DType.INT64)
        y = model.engine.tensor(targets, (batch_size, model.config.context_length), dtype=DType.INT64)
        optimizer.zero_grad()
        loss = next_token_cross_entropy(model(x), y)
        backward(loss)
        optimizer.step()
        value = float(loss.to_flat_list()[0])
        history.append(value)
        if local_step == 0 or (local_step + 1) % log_every == 0 or local_step + 1 == steps:
            elapsed = time.perf_counter() - training_started
            message = f"step {global_step + 1} train_loss={value:.6f} elapsed_seconds={elapsed:.3f}"
            if validation_text is not None:
                from .evaluation import evaluate
                validation_loss = evaluate(
                    model, validation_text, batch_size=batch_size,
                    batches=evaluation_batches, seed=seed + 10_000,
                )
                message += f" validation_loss={validation_loss:.6f}"
            print(message)
    return history, optimizer
