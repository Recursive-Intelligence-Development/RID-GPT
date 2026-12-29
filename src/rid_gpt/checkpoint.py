"""JSON model checkpoints with strict architecture and tensor-shape validation."""

import json
from pathlib import Path

from rid_v3.tensor import Tensor

from .config import GPTConfig
from .model import GPTLanguageModel


def save_checkpoint(model: GPTLanguageModel, path):
    if not isinstance(model, GPTLanguageModel):
        raise TypeError("model must be a GPTLanguageModel")
    payload = {
        "format": "rid-gpt-checkpoint-v1",
        "config": model.config.to_dict(),
        "parameters": [
            {"shape": list(parameter.tensor.shape),
             "values": parameter.tensor.to_flat_list()}
            for parameter in model.parameters()
        ],
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    temporary.replace(destination)


def load_checkpoint(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != "rid-gpt-checkpoint-v1":
        raise ValueError("unsupported RID-GPT checkpoint format")
    config = GPTConfig.from_dict(payload["config"])
    model = GPTLanguageModel(config)
    parameters = model.parameters()
    saved = payload.get("parameters")
    if not isinstance(saved, list) or len(saved) != len(parameters):
        raise ValueError("checkpoint parameter count does not match model")
    replacements = []
    for parameter, item in zip(parameters, saved, strict=True):
        shape = tuple(item["shape"])
        values = item["values"]
        if shape != parameter.tensor.shape or len(values) != parameter.tensor.numel:
            raise ValueError("checkpoint parameter shape does not match model")
        replacements.append(Tensor.from_flat(
            values, shape, requires_grad=True, engine=model.engine,
            dtype=parameter.tensor.dtype,
        ))
    for parameter, replacement in zip(parameters, replacements, strict=True):
        parameter._tensor = replacement
    return model
