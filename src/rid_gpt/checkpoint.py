"""Versioned model and resumable Adam checkpoints with tokenizer metadata."""

import json
import math
from pathlib import Path

from rid_v3.optim import Adam
from rid_v3.tensor import Tensor

from .config import GPTConfig
from .model import GPTLanguageModel
from .tokenizer import BPETokenizer, ByteTokenizer, tokenizer_from_dict


def _atomic_json(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)


def _parameters_payload(model):
    return [
        {"shape": list(parameter.tensor.shape), "values": parameter.tensor.to_flat_list()}
        for parameter in model.parameters()
    ]


def _restore_parameters(model, saved):
    parameters = model.parameters()
    if not isinstance(saved, list) or len(saved) != len(parameters):
        raise ValueError("checkpoint parameter count does not match model")
    replacements = []
    for parameter, item in zip(parameters, saved, strict=True):
        shape, values = tuple(item["shape"]), item["values"]
        if shape != parameter.tensor.shape or len(values) != parameter.tensor.numel:
            raise ValueError("checkpoint parameter shape does not match model")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
            raise ValueError("checkpoint contains non-finite parameter values")
        replacements.append(Tensor.from_flat(
            values, shape, requires_grad=True, engine=model.engine, dtype=parameter.tensor.dtype,
        ))
    for parameter, replacement in zip(parameters, replacements, strict=True):
        parameter._tensor = replacement


def _adam_payload(optimizer):
    if not isinstance(optimizer, Adam):
        raise TypeError("resumable checkpoints currently support RIDPy Adam")
    return {
        "class": "Adam",
        "learning_rate": optimizer.learning_rate,
        "beta1": optimizer.beta1,
        "beta2": optimizer.beta2,
        "epsilon": optimizer.epsilon,
        "step": optimizer.step_count,
        "first_moment": [optimizer._first_moment[id(p)] for p in optimizer.parameters],
        "second_moment": [optimizer._second_moment[id(p)] for p in optimizer.parameters],
    }


def _restore_adam(model, state):
    if not isinstance(state, dict) or state.get("class") != "Adam":
        raise ValueError("checkpoint does not contain supported Adam state")
    optimizer = Adam(
        model.parameters(), learning_rate=state["learning_rate"],
        beta1=state["beta1"], beta2=state["beta2"], epsilon=state["epsilon"],
    )
    if type(state.get("step")) is not int or state["step"] < 0:
        raise ValueError("invalid Adam step count")
    first, second = state.get("first_moment"), state.get("second_moment")
    params = optimizer.parameters
    if not isinstance(first, list) or not isinstance(second, list) or len(first) != len(params) or len(second) != len(params):
        raise ValueError("Adam moment count does not match model parameters")
    next_first, next_second = {}, {}
    for parameter, m, v in zip(params, first, second, strict=True):
        if len(m) != parameter.tensor.numel or len(v) != parameter.tensor.numel:
            raise ValueError("Adam moment shape does not match model parameters")
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in m + v):
            raise ValueError("checkpoint contains invalid Adam moments")
        next_first[id(parameter)] = [float(x) for x in m]
        next_second[id(parameter)] = [float(x) for x in v]
    optimizer._first_moment = next_first
    optimizer._second_moment = next_second
    optimizer._step = state["step"]
    return optimizer


def _model_tokenizer(model, tokenizer=None):
    selected = tokenizer or getattr(model, "tokenizer", None) or ByteTokenizer()
    if selected.vocab_size != model.config.vocab_size:
        raise ValueError("tokenizer vocabulary size does not match model configuration")
    return selected


def _restore_tokenizer(model, payload):
    tokenizer = tokenizer_from_dict(payload) if payload is not None else ByteTokenizer()
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("checkpoint tokenizer vocabulary does not match model configuration")
    model.tokenizer = tokenizer
    return tokenizer


def save_checkpoint(model: GPTLanguageModel, path, *, optimizer=None, training_state=None, tokenizer=None):
    if not isinstance(model, GPTLanguageModel):
        raise TypeError("model must be a GPTLanguageModel")
    selected = _model_tokenizer(model, tokenizer)
    is_bpe = isinstance(selected, BPETokenizer)
    payload = {
        "format": "rid-gpt-checkpoint-v3" if is_bpe else (
            "rid-gpt-checkpoint-v2" if optimizer is not None else "rid-gpt-checkpoint-v1"
        ),
        "config": model.config.to_dict(),
        "parameters": _parameters_payload(model),
    }
    if is_bpe:
        payload["tokenizer"] = selected.to_dict()
        payload["tokenizer_sha256"] = selected.fingerprint
    if optimizer is not None:
        payload["optimizer"] = _adam_payload(optimizer)
        payload["training_state"] = training_state or {}
    _atomic_json(path, payload)


def load_checkpoint(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") not in {
        "rid-gpt-checkpoint-v1", "rid-gpt-checkpoint-v2", "rid-gpt-checkpoint-v3",
    }:
        raise ValueError("unsupported RID-GPT checkpoint format")
    model = GPTLanguageModel(GPTConfig.from_dict(payload["config"]))
    _restore_parameters(model, payload.get("parameters"))
    tokenizer = _restore_tokenizer(model, payload.get("tokenizer"))
    if payload.get("format") == "rid-gpt-checkpoint-v3":
        if not isinstance(tokenizer, BPETokenizer):
            raise ValueError("V3 checkpoint must contain a BPE tokenizer")
        if payload.get("tokenizer_sha256") != tokenizer.fingerprint:
            raise ValueError("checkpoint tokenizer fingerprint mismatch")
    return model


def load_training_checkpoint(path):
    """Restore model, tokenizer, Adam state, and recorded training metadata."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") not in {"rid-gpt-checkpoint-v2", "rid-gpt-checkpoint-v3"}:
        raise ValueError("resume requires a rid-gpt-checkpoint-v2 or V3 checkpoint")
    model = GPTLanguageModel(GPTConfig.from_dict(payload["config"]))
    _restore_parameters(model, payload.get("parameters"))
    tokenizer = _restore_tokenizer(model, payload.get("tokenizer"))
    if payload.get("format") == "rid-gpt-checkpoint-v3":
        if not isinstance(tokenizer, BPETokenizer):
            raise ValueError("V3 checkpoint must contain a BPE tokenizer")
        if payload.get("tokenizer_sha256") != tokenizer.fingerprint:
            raise ValueError("checkpoint tokenizer fingerprint mismatch")
    optimizer = _restore_adam(model, payload.get("optimizer"))
    return model, optimizer, payload.get("training_state", {})
