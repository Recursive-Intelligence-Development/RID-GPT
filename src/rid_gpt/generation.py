"""Autoregressive token generation."""

from rid_v3.autograd import no_grad
from rid_v3.dtype import DType
from .model import GPTLanguageModel


def generate(model: GPTLanguageModel, prompt_ids, max_new_tokens: int = 64):
    if not isinstance(model, GPTLanguageModel):
        raise TypeError("model must be a GPTLanguageModel")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    tokens = list(prompt_ids)
    if not tokens:
        raise ValueError("prompt_ids cannot be empty")
    if any(type(token) is not int or not 0 <= token < model.config.vocab_size for token in tokens):
        raise ValueError("prompt contains an invalid token ID")
    was_training = model.training
    model.eval()
    try:
        with no_grad():
            for _ in range(max_new_tokens):
                context = tokens[-model.config.context_length:]
                inputs = model.engine.tensor(
                    context, (1, len(context)), dtype=DType.INT64,
                )
                logits = model(inputs)
                last = logits.to_flat_list()[-model.config.vocab_size:]
                next_token = max(range(len(last)), key=last.__getitem__)
                tokens.append(next_token)
    finally:
        model.train(was_training)
    return tokens
