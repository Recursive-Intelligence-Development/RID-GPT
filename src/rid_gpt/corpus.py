"""Strict, deterministic JSONL conversational corpus preparation."""

import hashlib
import json
import random
import unicodedata
from pathlib import Path


def _clean_text(value, label):
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n")).strip()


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
        return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}]}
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
    """Load prompt/completion or role-tagged conversation records with exact validation."""
    source = Path(path).read_bytes()
    try:
        decoded = source.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("conversation dataset must be UTF-8") from exc
    records = []
    seen = set()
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
    train = [record for index, record in enumerate(records) if index not in validation_indices]
    validation = [record for index, record in enumerate(records) if index in validation_indices]
    if not train or not validation:
        raise ValueError("conversation dataset is too small for the requested split")
    return train, validation


def encode_conversations(records):
    """Render conversations and mark assistant content bytes as supervised targets."""
    chunks = []
    target_mask = []
    if not records:
        raise ValueError("records cannot be empty")
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
            raise ValueError("records must be normalized conversation objects")
        rendered = []
        for message in record["messages"]:
            role = message["role"]
            content = message["content"]
            header = f"{role.capitalize()}: "
            rendered.append(header + content + "\n")
            target_mask.extend([False] * len(header.encode("utf-8")))
            target_mask.extend([role == "assistant"] * len(content.encode("utf-8")))
            target_mask.append(False)
        text = "".join(rendered)
        chunks.append(text)
        if index < len(records) - 1:
            target_mask.append(False)
    return "\n".join(chunks), target_mask
