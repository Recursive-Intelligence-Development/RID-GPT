"""Atomic model and resumable training checkpoints."""

import json
import math
from pathlib import Path

from rid_v3.tensor import Tensor

from .config import GPTConfig
from .model import GPTLanguageModel


def _parameter_payload(model):
    payload = []
    for parameter in model.parameters():
        values = parameter.tensor.to_flat_list()
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
            raise ValueError("model parameters must be finite numbers before checkpointing")
        payload.append({"shape": list(parameter.tensor.shape), "values": values})
    return payload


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
    try:
        config = GPTConfig.from_dict(payload["config"])
        model = GPTLanguageModel(config)
        parameters = model.parameters()
        saved = payload.get("parameters")
        if not isinstance(saved, list) or len(saved) != len(parameters):
            raise ValueError("checkpoint parameter count does not match model")
        replacements = []
        for parameter, item in zip(parameters, saved, strict=True):
            if not isinstance(item, dict):
                raise ValueError("checkpoint parameter entry must be an object")
            shape, values = tuple(item["shape"]), item["values"]
            if shape != parameter.tensor.shape or not isinstance(values, list) or len(values) != parameter.tensor.numel:
                raise ValueError("checkpoint parameter shape or value count does not match model")
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
                raise ValueError("checkpoint parameters must be finite numbers")
            replacements.append(Tensor.from_flat(
                values, shape, requires_grad=True, engine=model.engine, dtype=parameter.tensor.dtype,
            ))
        for parameter, replacement in zip(parameters, replacements, strict=True):
            parameter._tensor = replacement
        return model
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("malformed RID-GPT checkpoint model payload") from exc


def _read_payload(path):
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("checkpoint is not valid UTF-8 JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("checkpoint root must be a JSON object")
    return payload


def load_checkpoint(path):
    payload = _read_payload(path)
    if payload.get("format") not in {"rid-gpt-checkpoint-v1", "rid-gpt-training-checkpoint-v2"}:
        raise ValueError("unsupported RID-GPT checkpoint format")
    return _restore_model(payload)


def save_training_checkpoint(model, optimizer, path, *, global_step, run_metadata):
    """Save model weights, Adam moments, optimizer hyperparameters and run identity."""
    from rid_v3.optim import Adam
    if not isinstance(model, GPTLanguageModel) or type(optimizer) is not Adam:
        raise TypeError("resumable checkpoints require a GPTLanguageModel and RIDPy Adam optimizer")
    if tuple(optimizer.parameters) != tuple(model.parameters()):
        raise ValueError("optimizer must be bound to this model's parameters")
    if type(global_step) is not int or global_step < 0 or optimizer.step_count != global_step:
        raise ValueError("global_step must equal the optimizer's non-negative step_count")
    if not isinstance(run_metadata, dict):
        raise TypeError("run_metadata must be a dictionary")
    moments = []
    for parameter in model.parameters():
        key = id(parameter)
        first = optimizer._first_moment[key]
        second = optimizer._second_moment[key]
        if len(first) != parameter.tensor.numel or len(second) != parameter.tensor.numel:
            raise ValueError("optimizer moment shape does not match parameter")
        if any(not math.isfinite(float(v)) for v in first + second):
            raise ValueError("optimizer moments must be finite")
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
    payload = _read_payload(path)
    if payload.get("format") != "rid-gpt-training-checkpoint-v2":
        raise ValueError("checkpoint does not contain resumable training state")
    try:
        model = _restore_model(payload)
        saved = payload["optimizer"]
        if not isinstance(saved, dict) or saved.get("class") != "Adam":
            raise ValueError("unsupported optimizer in resumable checkpoint")
        numeric = ("learning_rate", "beta1", "beta2", "epsilon")
        if any(type(saved.get(k)) not in (int, float) or not math.isfinite(saved[k]) for k in numeric):
            raise ValueError("optimizer hyperparameters must be finite numbers")
        optimizer = Adam(
            model.parameters(), saved["learning_rate"],
            beta1=saved["beta1"], beta2=saved["beta2"], epsilon=saved["epsilon"],
        )
        moments = saved.get("moments")
        if not isinstance(moments, list) or len(moments) != len(optimizer.parameters):
            raise ValueError("optimizer moment count does not match model")
        for parameter, item in zip(optimizer.parameters, moments, strict=True):
            if not isinstance(item, dict):
                raise ValueError("optimizer moment entry must be an object")
            first, second = item["first"], item["second"]
            if not isinstance(first, list) or not isinstance(second, list):
                raise ValueError("optimizer moments must be arrays")
            if len(first) != parameter.tensor.numel or len(second) != parameter.tensor.numel:
                raise ValueError("optimizer moment size does not match parameter")
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in first + second):
                raise ValueError("optimizer moments must be finite numbers")
            if any(v < 0 for v in second):
                raise ValueError("Adam second moments cannot be negative")
            optimizer._first_moment[id(parameter)] = [float(v) for v in first]
            optimizer._second_moment[id(parameter)] = [float(v) for v in second]
        step = payload["global_step"]
        if (type(step) is not int or step < 0
                or type(saved.get("step_count")) is not int
                or step != saved.get("step_count")):
            raise ValueError("checkpoint global step and optimizer step are inconsistent")
        optimizer._step = step
        metadata = payload.get("run_metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("checkpoint run_metadata must be an object")
        return model, optimizer, step, metadata
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("malformed RID-GPT training checkpoint") from exc
