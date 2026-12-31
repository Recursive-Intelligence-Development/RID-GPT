"""Atomic model and resumable training checkpoints."""

import json
import math
from pathlib import Path

from rid_v3.tensor import Tensor

from .config import GPTConfig
from .model import GPTLanguageModel


def _parameter_payload(model):
    return [
        {"shape": list(parameter.tensor.shape), "values": parameter.tensor.to_flat_list()}
        for parameter in model.parameters()
    ]


def _write_json(payload, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    temporary.replace(destination)


def save_checkpoint(model: GPTLanguageModel, path):
    """Save model parameters for inference (backward-compatible v1 format)."""
    if not isinstance(model, GPTLanguageModel):
        raise TypeError("model must be a GPTLanguageModel")
    _write_json({
        "format": "rid-gpt-checkpoint-v1",
        "config": model.config.to_dict(),
        "parameters": _parameter_payload(model),
    }, path)


def _restore_model(payload):
    config = GPTConfig.from_dict(payload["config"])
    model = GPTLanguageModel(config)
    parameters = model.parameters()
    saved = payload.get("parameters")
    if not isinstance(saved, list) or len(saved) != len(parameters):
        raise ValueError("checkpoint parameter count does not match model")
    replacements = []
    for parameter, item in zip(parameters, saved, strict=True):
        shape, values = tuple(item["shape"]), item["values"]
        if shape != parameter.tensor.shape or len(values) != parameter.tensor.numel:
            raise ValueError("checkpoint parameter shape does not match model")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
            raise ValueError("checkpoint parameters must be finite numbers")
        replacements.append(Tensor.from_flat(
            values, shape, requires_grad=True, engine=model.engine, dtype=parameter.tensor.dtype,
        ))
    for parameter, replacement in zip(parameters, replacements, strict=True):
        parameter._tensor = replacement
    return model


def load_checkpoint(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") not in {"rid-gpt-checkpoint-v1", "rid-gpt-training-checkpoint-v2"}:
        raise ValueError("unsupported RID-GPT checkpoint format")
    return _restore_model(payload)


def save_training_checkpoint(model, optimizer, path, *, global_step, run_metadata):
    """Save model weights, Adam moments, optimizer hyperparameters and run identity."""
    from rid_v3.optim import Adam
    if not isinstance(model, GPTLanguageModel) or not isinstance(optimizer, Adam):
        raise TypeError("resumable checkpoints require a GPTLanguageModel and RIDPy Adam optimizer")
    if type(global_step) is not int or global_step < 0 or optimizer.step_count != global_step:
        raise ValueError("global_step must equal the optimizer's non-negative step_count")
    parameters = model.parameters()
    moments = []
    for parameter in parameters:
        key = id(parameter)
        first = optimizer._first_moment[key]
        second = optimizer._second_moment[key]
        if len(first) != parameter.tensor.numel or len(second) != parameter.tensor.numel:
            raise ValueError("optimizer moment shape does not match parameter")
        moments.append({"first": first, "second": second})
    _write_json({
        "format": "rid-gpt-training-checkpoint-v2",
        "config": model.config.to_dict(),
        "parameters": _parameter_payload(model),
        "optimizer": {
            "class": type(optimizer).__name__,
            "learning_rate": optimizer.learning_rate,
            "beta1": optimizer.beta1,
            "beta2": optimizer.beta2,
            "epsilon": optimizer.epsilon,
            "step_count": optimizer.step_count,
            "moments": moments,
        },
        "global_step": global_step,
        "run_metadata": run_metadata,
    }, path)


def load_training_checkpoint(path):
    """Restore model and optimizer state for exact continuation of an Adam run."""
    from rid_v3.optim import Adam
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != "rid-gpt-training-checkpoint-v2":
        raise ValueError("checkpoint does not contain resumable training state")
    model = _restore_model(payload)
    saved = payload.get("optimizer", {})
    if saved.get("class") != "Adam":
        raise ValueError("unsupported optimizer in resumable checkpoint")
    optimizer = Adam(
        model.parameters(), saved["learning_rate"],
        beta1=saved["beta1"], beta2=saved["beta2"], epsilon=saved["epsilon"],
    )
    moments = saved.get("moments")
    if not isinstance(moments, list) or len(moments) != len(optimizer.parameters):
        raise ValueError("optimizer moment count does not match model")
    for parameter, item in zip(optimizer.parameters, moments, strict=True):
        first, second = item["first"], item["second"]
        if len(first) != parameter.tensor.numel or len(second) != parameter.tensor.numel:
            raise ValueError("optimizer moment size does not match parameter")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in first + second):
            raise ValueError("optimizer moments must be finite numbers")
        optimizer._first_moment[id(parameter)] = [float(v) for v in first]
        optimizer._second_moment[id(parameter)] = [float(v) for v in second]
    step = payload.get("global_step")
    if type(step) is not int or step < 0 or step != saved.get("step_count"):
        raise ValueError("checkpoint global step and optimizer step are inconsistent")
    optimizer._step = step
    return model, optimizer, step, payload.get("run_metadata", {})
