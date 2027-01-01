"""Curate the English subset of OpenAssistant OASST1 into RID-GPT JSONL.

The source is pinned to its resolved Hugging Face dataset commit and its
official train/validation splits are kept separate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

SOURCE_ID = "OpenAssistant/oasst1"
SOURCE_URL = "https://huggingface.co/datasets/OpenAssistant/oasst1"
SOURCE_LICENSE = "Apache-2.0"
FILTER_POLICY = {
    "lang": "en",
    "deleted": False,
    "synthetic": False,
    "review_result": True,
    "tree_state": "ready_for_export",
    "roles": ["prompter", "assistant"],
    "conversation_policy": "one longest root-to-leaf path per message_tree_id; ties prefer lower response ranks",
}


def _is_eligible(row: dict) -> bool:
    return (
        row.get("lang") == "en"
        and row.get("role") in {"prompter", "assistant"}
        and row.get("deleted") is False
        and row.get("synthetic") is False
        and row.get("review_result") is True
        and row.get("tree_state") == "ready_for_export"
        and isinstance(row.get("text"), str)
        and bool(row["text"].strip())
        and isinstance(row.get("message_id"), str)
        and isinstance(row.get("message_tree_id"), str)
    )


def _rank_key(row: dict) -> tuple:
    rank = row.get("rank")
    return (rank is None, rank if isinstance(rank, int) else 0, row["message_id"])


def _best_path(rows: list[dict]) -> list[dict]:
    by_id = {row["message_id"]: row for row in rows}
    children: dict[str, list[dict]] = {}
    roots = []
    for row in rows:
        parent_id = row.get("parent_id")
        if parent_id is None:
            roots.append(row)
        elif parent_id in by_id:
            children.setdefault(parent_id, []).append(row)

    def best_from(node: dict, visiting: frozenset[str]) -> list[dict]:
        message_id = node["message_id"]
        if message_id in visiting:
            return [node]
        next_visiting = visiting | {message_id}
        descendants = children.get(message_id, [])
        if not descendants:
            return [node]
        candidates = [
            best_from(child, next_visiting)
            for child in sorted(descendants, key=_rank_key)
        ]
        # Prefer the most complete dialogue; rank and IDs make ties deterministic.
        best_descendant = max(
            candidates,
            key=lambda path: (
                len(path),
                -sum((item.get("rank") if isinstance(item.get("rank"), int) else 10**6) for item in path),
                tuple(item["message_id"] for item in path),
            ),
        )
        return [node] + best_descendant

    if not roots:
        return []
    paths = [best_from(root, frozenset()) for root in sorted(roots, key=_rank_key)]
    return max(paths, key=lambda path: (len(path), tuple(item["message_id"] for item in path)))


def build_conversations(rows: Iterable[dict]) -> tuple[list[dict], dict]:
    """Convert eligible OASST1 trees into one deterministic conversation each."""
    trees: dict[str, list[dict]] = {}
    input_rows = 0
    eligible_rows = 0
    for row in rows:
        input_rows += 1
        if not _is_eligible(row):
            continue
        eligible_rows += 1
        trees.setdefault(row["message_tree_id"], []).append(row)

    conversations = []
    seen = set()
    dropped_short = 0
    duplicates = 0
    for tree_id in sorted(trees):
        path = _best_path(trees[tree_id])
        messages = []
        for row in path:
            role = "user" if row["role"] == "prompter" else "assistant"
            messages.append({"role": role, "content": row["text"].strip()})
        if len(messages) < 2 or not any(m["role"] == "user" for m in messages) or not any(
            m["role"] == "assistant" for m in messages
        ):
            dropped_short += 1
            continue
        record = {"messages": messages}
        key = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        conversations.append(record)

    return conversations, {
        "rows_seen": input_rows,
        "eligible_rows": eligible_rows,
        "conversation_trees": len(trees),
        "conversations": len(conversations),
        "dropped_short_or_incomplete": dropped_short,
        "duplicate_conversations_removed": duplicates,
    }


def _write_jsonl(path: Path, records: list[dict]) -> dict:
    payload = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        for record in records
    ).encode("utf-8")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return {"records": len(records), "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def prepare_oasst1(output_dir: str | Path) -> dict:
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            'Install the optional corpus dependencies with: python -m pip install -e ".[corpus]"'
        ) from exc

    info = HfApi().dataset_info(SOURCE_ID)
    revision = info.sha
    dataset = load_dataset(SOURCE_ID, revision=revision)
    if "train" not in dataset or "validation" not in dataset:
        raise RuntimeError("OASST1 must provide official train and validation splits")

    train_tree_ids = {
        row["message_tree_id"] for row in dataset["train"] if _is_eligible(row)
    }
    validation_tree_ids = {
        row["message_tree_id"] for row in dataset["validation"] if _is_eligible(row)
    }
    overlapping_trees = train_tree_ids & validation_tree_ids
    if overlapping_trees:
        raise RuntimeError(
            f"official source splits share {len(overlapping_trees)} conversation trees; refusing leakage"
        )

    train_records, train_stats = build_conversations(dataset["train"])
    validation_records, validation_stats = build_conversations(dataset["validation"])
    if not train_records or not validation_records:
        raise RuntimeError("OASST1 filtering produced an empty train or validation split")

    # Never allow exact conversation content to cross the official split boundary.
    train_keys = {
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for record in train_records
    }
    before = len(validation_records)
    validation_records = [
        record for record in validation_records
        if json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) not in train_keys
    ]
    validation_duplicates = before - len(validation_records)
    if not validation_records:
        raise RuntimeError("validation split became empty after train/validation deduplication")

    destination = Path(output_dir)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(f"output directory is not an empty directory: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    outputs = {
        "train.jsonl": _write_jsonl(destination / "train.jsonl", train_records),
        "validation.jsonl": _write_jsonl(destination / "validation.jsonl", validation_records),
    }
    manifest = {
        "format": "rid-gpt-curated-dataset-v1",
        "source": SOURCE_ID,
        "source_url": SOURCE_URL,
        "source_revision": revision,
        "license": SOURCE_LICENSE,
        "language": "en",
        "filters": FILTER_POLICY,
        "overlapping_train_validation_tree_ids": len(overlapping_trees),
        "splits": {
            "train": {**train_stats, **outputs["train.jsonl"]},
            "validation": {
                **validation_stats,
                **outputs["validation.jsonl"],
                "exact_train_duplicates_removed": validation_duplicates,
            },
        },
        "notes": [
            "Only the English, non-deleted, non-synthetic, review-approved, ready-for-export messages are retained.",
            "One deterministic longest root-to-leaf path is selected per conversation tree.",
            "The official validation split remains held out and is never copied into training.",
            "The source dataset is licensed Apache-2.0; retain this manifest and cite OpenAssistant when redistributing derived corpus artifacts.",
        ],
    }
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Curate OpenAssistant OASST1 for RID-GPT")
    parser.add_argument("--output-dir", default="data/oasst1")
    args = parser.parse_args(argv)
    try:
        manifest = prepare_oasst1(args.output_dir)
    except (RuntimeError, FileExistsError, OSError) as exc:
        parser.error(str(exc))
    print(
        "Prepared OASST1: "
        f"{manifest['splits']['train']['records']} train conversations, "
        f"{manifest['splits']['validation']['records']} validation conversations."
    )
    print(f"Manifest: {Path(args.output_dir) / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
