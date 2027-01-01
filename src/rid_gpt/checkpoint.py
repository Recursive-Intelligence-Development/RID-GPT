"""Versioned model and resumable Adam checkpoints."""

import json
import math
from pathlib import Path

from rid_v3.optim import Adam
from rid_v3.tensor import Tensor

from .config import GPTConfig
from .model import GPTLanguageModel
from .tokenizer import ByteTokenizer, tokenizer_from_dict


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


def save_checkpoint(model: GPTLanguageModel, path, *, optimizer=None, training_state=None):
    if not isinstance(model, GPTLanguageModel):
        raise TypeError("model must be a GPTLanguageModel")
    payload = {
        "format": "rid-gpt-checkpoint-v3",
        "config": model.config.to_dict(),
        "tokenizer": model.tokenizer.to_dict(),
        "parameters": _parameters_payload(model),
    }
    if optimizer is not None:
        payload["optimizer"] = _adam_payload(optimizer)
        payload["training_state"] = training_state or {}
    _atomic_json(path, payload)


def load_checkpoint(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    checkpoint_format = payload.get("format")
    if checkpoint_format not in {"rid-gpt-checkpoint-v1", "rid-gpt-checkpoint-v2", "rid-gpt-checkpoint-v3"}:
        raise ValueError("unsupported RID-GPT checkpoint format")
    tokenizer = (
        tokenizer_from_dict(payload["tokenizer"])
        if checkpoint_format == "rid-gpt-checkpoint-v3"
        else ByteTokenizer()
    )
    model = GPTLanguageModel(GPTConfig.from_dict(payload["config"]), tokenizer=tokenizer)
    _restore_parameters(model, payload.get("parameters"))
    return model


def load_training_checkpoint(path):
    """Restore model, Adam state, and recorded training metadata."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    checkpoint_format = payload.get("format")
    if checkpoint_format not in {"rid-gpt-checkpoint-v2", "rid-gpt-checkpoint-v3"}:
        raise ValueError("resume requires a rid-gpt-checkpoint-v2 or v3 checkpoint")
    tokenizer = (
        tokenizer_from_dict(payload["tokenizer"])
        if checkpoint_format == "rid-gpt-checkpoint-v3"
        else ByteTokenizer()
    )
    model = GPTLanguageModel(GPTConfig.from_dict(payload["config"]), tokenizer=tokenizer)
    _restore_parameters(model, payload.get("parameters"))
    optimizer = _restore_adam(model, payload.get("optimizer"))
    return model, optimizer, payload.get("training_state", {})
