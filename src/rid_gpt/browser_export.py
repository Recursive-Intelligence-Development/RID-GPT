"""Export a RID-GPT checkpoint to a deterministic browser inference artifact.

The first artifact version deliberately supports the legacy UTF-8 byte tokenizer
and float64 weights. It is a portable reference format, not a lossy WebGPU pack.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

from rid_v3.nn import Parameter

from .checkpoint import load_checkpoint

_MAGIC = b"RIDGPT01"
_FORMAT = "rid-gpt-browser-v1"
_MAX_HEADER_BYTES = 4 * 1024 * 1024


def _named_parameters(model):
    """Return parameters in the exact order used by Module.parameters()."""
    found = []
    seen = set()

    def visit(value, path):
        if isinstance(value, Parameter):
            if id(value) not in seen:
                seen.add(id(value))
                found.append((path, value))
        elif isinstance(value, (tuple, list)):
            for index, child in enumerate(value):
                visit(child, f"{path}.{index}" if path else str(index))
        elif hasattr(value, "__dict__") and value.__class__.__module__.startswith("rid_v3"):
            for name, child in vars(value).items():
                if name.startswith("_"):
                    continue
                visit(child, f"{path}.{name}" if path else name)

    visit(model, "model")
    expected = model.parameters()
    if len(found) != len(expected) or any(
        parameter is not expected[index]
        for index, (_, parameter) in enumerate(found)
    ):
        raise ValueError("named parameter traversal does not match RIDPy parameter order")
    return found


def export_checkpoint(checkpoint_path, output_path):
    """Write a deterministic, checksummed RID-GPT browser artifact."""
    model = load_checkpoint(checkpoint_path)
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is not None and tokenizer.__class__.__name__ != "ByteTokenizer":
        raise ValueError("browser artifact v1 supports only the UTF-8 byte tokenizer")
    if model.config.vocab_size != 256:
        raise ValueError("browser artifact v1 requires vocab_size=256")

    payload_parts = []
    tensor_entries = []
    offset = 0
    for name, parameter in _named_parameters(model):
        tensor = parameter.tensor
        if str(tensor.dtype).lower().split(".")[-1] != "float64":
            raise ValueError(f"unsupported parameter dtype for {name}: {tensor.dtype}")
        values = tensor.to_flat_list()
        raw = struct.pack("<" + "d" * len(values), *values)
        tensor_entries.append({
            "name": name,
            "shape": list(tensor.shape),
            "dtype": "float64",
            "offset": offset,
            "length": len(values),
            "nbytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
        payload_parts.append(raw)
        offset += len(raw)

    weight_payload = b"".join(payload_parts)
    header = {
        "format": _FORMAT,
        "architecture": "rid-gpt-causal-transformer-v1",
        "config": model.config.to_dict(),
        "tokenizer": {
            "format": "utf8-byte-v1",
            "vocab_size": 256,
            "fingerprint": hashlib.sha256(
                b'{"format":"utf8-byte-v1","vocab_size":256}'
            ).hexdigest(),
        },
        "weight_dtype": "float64",
        "endianness": "little",
        "tensor_count": len(tensor_entries),
        "tensors": tensor_entries,
        "payload_nbytes": len(weight_payload),
        "payload_sha256": hashlib.sha256(weight_payload).hexdigest(),
    }
    header_bytes = json.dumps(
        header, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    if len(header_bytes) > _MAX_HEADER_BYTES:
        raise ValueError("browser artifact header exceeds the supported size limit")

    artifact = _MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + weight_payload
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(artifact)
    temporary.replace(destination)
    return {
        "path": str(destination),
        "bytes": len(artifact),
        "sha256": hashlib.sha256(artifact).hexdigest(),
        "tensor_count": len(tensor_entries),
        "payload_sha256": header["payload_sha256"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Export a RID-GPT checkpoint for private browser-side inference."
    )
    parser.add_argument("--checkpoint", required=True, help="Input RID-GPT JSON checkpoint")
    parser.add_argument("--output", required=True, help="Output .ridgpt browser artifact")
    args = parser.parse_args(argv)
    result = export_checkpoint(args.checkpoint, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
