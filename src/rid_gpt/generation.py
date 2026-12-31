"""Autoregressive token generation with greedy or seeded top-k sampling."""

import math
import random

from rid_v3.autograd import no_grad
from rid_v3.dtype import DType

from .model import GPTLanguageModel


def generate(
    model: GPTLanguageModel,
    prompt_ids,
    max_new_tokens: int = 64,
    *,
    temperature: float = 0.0,
    top_k: int = 40,
    seed: int = 0,
):
    """Generate tokens; temperature=0 preserves deterministic greedy decoding.

    Positive temperatures use seeded top-k sampling, making evaluation
    reproducible while avoiding the brittle argmax-only continuation path.
    """
    if not isinstance(model, GPTLanguageModel):
        raise TypeError("model must be a GPTLanguageModel")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be a finite non-negative number")
    if type(top_k) is not int or not 1 <= top_k <= model.config.vocab_size:
        raise ValueError("top_k must be an integer within the vocabulary size")
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    tokens = list(prompt_ids)
    if not tokens:
        raise ValueError("prompt_ids cannot be empty")
    if any(type(token) is not int or not 0 <= token < model.config.vocab_size for token in tokens):
        raise ValueError("prompt contains an invalid token ID")
    rng = random.Random(seed)
    was_training = model.training
    model.eval()
    try:
        with no_grad():
            for _ in range(max_new_tokens):
                context = tokens[-model.config.context_length:]
                inputs = model.engine.tensor(context, (1, len(context)), dtype=DType.INT64)
                logits = model(inputs)
                last = logits.to_flat_list()[-model.config.vocab_size:]
                if temperature == 0:
                    next_token = max(range(len(last)), key=last.__getitem__)
                else:
                    candidates = sorted(
                        range(len(last)), key=last.__getitem__, reverse=True,
                    )[:top_k]
                    scaled = [last[index] / temperature for index in candidates]
                    peak = max(scaled)
                    weights = [math.exp(value - peak) for value in scaled]
                    threshold = rng.random() * sum(weights)
                    cumulative = 0.0
                    next_token = candidates[-1]
                    for token_id, weight in zip(candidates, weights, strict=True):
                        cumulative += weight
                        if cumulative >= threshold:
                            next_token = token_id
                            break
                tokens.append(next_token)
    finally:
        model.train(was_training)
    return tokens
