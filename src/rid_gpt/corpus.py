"""Deterministic conversation corpus preparation with token-aligned loss masks."""

import hashlib
import json
import random
import unicodedata
from pathlib import Path


def _clean_text(value, label):
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return unicodedata.normalize(
        "NFC", value.replace("\r\n", "\n").replace("\r", "\n")
    ).strip()


def _normalise_record(value, line_number):
    if not isinstance(value, dict):
        raise ValueError(f"line {line_number}: record must be a JSON object")
    if "prompt" in value or "completion" in value:
        if set(value) - {"prompt", "completion"} or "prompt" not in value or "completion" not in value:
            raise ValueError(f"line {line_number}: expected only prompt and completion fields")
        prompt = _clean_text(value["prompt"], "prompt")
        completion = _clean_text(value["completion"], "completion")
        if not prompt or not completion:
            raise ValueError(f"line {line_number}: prompt and completion cannot be empty")
        return {"messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ]}
    messages = value.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"line {line_number}: expected prompt/completion or a non-empty messages array")
    normalized = []
    assistant_count = 0
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ValueError(f"line {line_number}: message {index} must contain role and content")
        role = message["role"]
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"line {line_number}: unsupported message role {role!r}")
        text = _clean_text(message["content"], f"message {index} content")
        if not text:
            raise ValueError(f"line {line_number}: message {index} cannot be empty")
        normalized.append({"role": role, "content": text})
        assistant_count += role == "assistant"
    if assistant_count == 0:
        raise ValueError(f"line {line_number}: conversation must contain an assistant response")
    return {"messages": normalized}


def load_conversation_jsonl(path, *, require_multiple=True):
    """Load and deduplicate normalized prompt/completion or role-tagged records."""
    source = Path(path).read_bytes()
    try:
        decoded = source.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("conversation dataset must be UTF-8") from exc
    records, seen = [], set()
    duplicates = 0
    for line_number, line in enumerate(decoded.splitlines(), 1):
        if not line.strip():
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
        record = _normalise_record(parsed, line_number)
        key = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        records.append(record)
    minimum = 2 if require_multiple else 1
    if len(records) < minimum:
        raise ValueError(
            "conversation dataset needs at least two unique records for a held-out split"
            if require_multiple else "conversation dataset must contain at least one unique record"
        )
    return records, {
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "source_bytes": len(source),
        "records": len(records),
        "duplicates_removed": duplicates,
    }


def split_conversations(records, validation_fraction=0.1, seed=17):
    if not isinstance(records, list) or len(records) < 2:
        raise ValueError("records must contain at least two conversations")
    if type(validation_fraction) not in (int, float) or not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    indices = list(range(len(records)))
    random.Random(seed).shuffle(indices)
    validation_count = max(1, int(round(len(records) * validation_fraction)))
    validation_indices = set(indices[:validation_count])
    training = [record for index, record in enumerate(records) if index not in validation_indices]
    validation = [record for index, record in enumerate(records) if index in validation_indices]
    if not training or not validation:
        raise ValueError("conversation dataset is too small for the requested split")
    return training, validation


def render_conversations(records):
    """Render normalized conversations for fitting a tokenizer on training records only."""
    if not records:
        raise ValueError("records cannot be empty")
    chunks = []
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
            raise ValueError("records must be normalized conversation objects")
        chunks.append("".join(
            f"{message['role'].capitalize()}: {message['content']}\n"
            for message in record["messages"]
        ))
    return "\n".join(chunks)


def encode_conversations(records, tokenizer):
    """Return full-stream token IDs and mask tokens wholly inside assistant bodies.

    Tokenization is performed once over the exact rendered conversation, so
    training IDs match inference IDs. Tokens that straddle an assistant/body
    boundary are left unsupervised rather than assigning a partial token loss.
    """
    if not records:
        raise ValueError("records cannot be empty")
    if not hasattr(tokenizer, "encode_with_offsets"):
        raise TypeError("tokenizer must provide encode_with_offsets")
    pieces = []
    supervised_ranges = []
    byte_offset = 0
    for record_index, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
            raise ValueError("records must be normalized conversation objects")
        for message in record["messages"]:
            role = message["role"]
            if role not in {"system", "user", "assistant"}:
                raise ValueError(f"unsupported message role: {role!r}")
            header = f"{role.capitalize()}: "
            content = message["content"]
            pieces.append(header)
            byte_offset += len(header.encode("utf-8"))
            content_start = byte_offset
            pieces.append(content)
            byte_offset += len(content.encode("utf-8"))
            if role == "assistant":
                supervised_ranges.append((content_start, byte_offset))
            pieces.append("\\n")
            byte_offset += 1
        if record_index < len(records) - 1:
            pieces.append("\\n")
            byte_offset += 1
    rendered = "".join(pieces)
    token_ids, offsets = tokenizer.encode_with_offsets(rendered)
    target_mask = [
        any(start <= token_start and token_end <= end for start, end in supervised_ranges)
        for token_start, token_end in offsets
    ]
    if len(token_ids) != len(target_mask):
        raise RuntimeError("token and supervision mask lengths diverged")
    if not any(target_mask):
        raise ValueError("conversation corpus contains no assistant target tokens")
    return token_ids, target_mask

def _write_jsonl(path, records):
    payload = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        for record in records
    ).encode("utf-8")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return {
        "records": len(records),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def prepare_corpus_main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Validate and split a conversational JSONL corpus")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    records, stats = load_conversation_jsonl(args.input)
    training, validation = split_conversations(records, args.validation_fraction, args.seed)
    destination = Path(args.output_dir)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        parser.error("output directory must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    outputs = {
        "train.jsonl": _write_jsonl(destination / "train.jsonl", training),
        "validation.jsonl": _write_jsonl(destination / "validation.jsonl", validation),
    }
    manifest = {
        "format": "rid-gpt-corpus-manifest-v1",
        **stats,
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "outputs": outputs,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"prepared {len(records)} unique conversations in {destination}")
