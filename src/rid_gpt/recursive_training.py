"""Verified data and acceptance gates for recursive capability development."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path


CORRECTIONS_FORMAT = "rid-gpt-recursive-corrections-v1"
REVIEW_FORMAT = "rid-gpt-recursive-review-v1"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise(value: str) -> str:
    return " ".join(value.casefold().split())


def load_reviewed_corrections(path: str | Path, held_out_prompts: list[str]) -> list[dict]:
    """Load only explicitly approved, evidence-backed corrections.

    A model-generated answer is never accepted as its own ground truth.
    """
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("format") != CORRECTIONS_FORMAT:
        raise ValueError(f"corrections file must use {CORRECTIONS_FORMAT}")
    items = payload.get("corrections")
    if not isinstance(items, list):
        raise ValueError("corrections must be a list")

    held_out = {_normalise(prompt) for prompt in held_out_prompts}
    approved = []
    seen_ids = set()
    seen_prompts = set()
    required_text = ("id", "topic", "prompt", "target", "evidence", "reviewed_by")
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"correction {index} must be an object")
        if item.get("approved") is not True:
            continue
        for key in required_text:
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f"approved correction {index} requires non-empty {key}")
        identifier = item["id"].strip()
        prompt = item["prompt"].strip()
        normalised_prompt = _normalise(prompt)
        if identifier in seen_ids:
            raise ValueError(f"duplicate correction id: {identifier}")
        if normalised_prompt in held_out:
            raise ValueError("a held-out evaluation prompt cannot be used as a training correction")
        if normalised_prompt in seen_prompts:
            raise ValueError("duplicate correction prompt")
        seen_ids.add(identifier)
        seen_prompts.add(normalised_prompt)
        approved.append({
            "id": identifier,
            "topic": item["topic"].strip(),
            "prompt": prompt,
            "target": item["target"].strip(),
            "evidence": item["evidence"].strip(),
            "reviewed_by": item["reviewed_by"].strip(),
        })
    if items and not approved:
        raise ValueError("corrections file contains no approved examples")
    return approved


def build_recursive_corpus(
    base_text: str,
    corrections: list[dict],
    *,
    seed: int,
    correction_repeats: int = 1,
) -> tuple[str, dict]:
    """Mix the stable replay corpus with approved corrective examples.

    Correction repetition is explicit and recorded so its influence can be
    measured rather than silently changing the training distribution.
    """
    if not isinstance(base_text, str) or not base_text.strip():
        raise ValueError("base corpus must be a non-empty string")
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if type(correction_repeats) is not int or correction_repeats < 1:
        raise ValueError("correction_repeats must be a positive integer")
    base_records = [line.strip() for line in base_text.splitlines() if line.strip()]
    if not base_records:
        raise ValueError("base corpus contains no non-empty records")

    correction_records = []
    for item in corrections:
        correction_records.append(
            "### Instruction:\n"
            f"{item['prompt']}\n"
            "### Verified response:\n"
            f"{item['target']}\n"
            "### Verification evidence:\n"
            f"{item['evidence']}\n"
            f"### Topic: {item['topic']}"
        )

    mixed = list(base_records)
    for _ in range(correction_repeats):
        mixed.extend(correction_records)
    random.Random(seed).shuffle(mixed)
    corpus = "\n\n".join(mixed) + "\n"
    base_bytes = sum(len(record.encode("utf-8")) for record in base_records)
    correction_bytes = sum(len(record.encode("utf-8")) for record in correction_records) * correction_repeats
    mixed_bytes = base_bytes + correction_bytes
    manifest = {
        "format": "rid-gpt-recursive-corpus-v1",
        "base_record_count": len(base_records),
        "approved_correction_count": len(corrections),
        "correction_repeats": correction_repeats,
        "correction_record_count_in_training_mix": len(correction_records) * correction_repeats,
        "base_bytes_in_training_mix": base_bytes,
        "correction_bytes_in_training_mix": correction_bytes,
        "estimated_correction_byte_share": (correction_bytes / mixed_bytes) if mixed_bytes else 0.0,
        "total_record_count": len(mixed),
        "shuffle_seed": seed,
        "base_corpus_sha256": hashlib.sha256(base_text.encode("utf-8")).hexdigest(),
        "correction_ids": [item["id"] for item in corrections],
        "corpus_bytes": len(corpus.encode("utf-8")),
        "corpus_sha256": hashlib.sha256(corpus.encode("utf-8")).hexdigest(),
        "limitations": (
            "The replay mix reduces forgetting risk but does not guarantee retention. "
            "The contiguous validation split and independent held-out evaluation remain required."
        ),
    }
    return corpus, manifest


def validate_parent_acceptance(path: str | Path, checkpoint_path: str | Path) -> dict:
    """Require a completed, two-reviewer, regression-aware acceptance record."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("format") != REVIEW_FORMAT:
        raise ValueError(f"parent review must use {REVIEW_FORMAT}")
    if payload.get("decision") != "accept":
        raise ValueError("parent checkpoint review decision must be 'accept'")
    if payload.get("candidate_checkpoint_sha256") != sha256_file(checkpoint_path):
        raise ValueError("parent review checkpoint hash does not match the supplied checkpoint")

    samples = payload.get("samples")
    reviewers = payload.get("reviewers")
    if not isinstance(samples, list) or not samples:
        raise ValueError("parent review must contain evaluated samples")
    if not isinstance(reviewers, list) or len(reviewers) < 2 or any(not isinstance(r, dict) for r in reviewers):
        raise ValueError("parent checkpoint needs at least two independent reviewers")
    reviewer_ids = [r.get("reviewer_id", "").strip() for r in reviewers]
    if len(reviewer_ids) < 2 or any(not value for value in reviewer_ids) or len(set(reviewer_ids)) != len(reviewer_ids):
        raise ValueError("parent review needs two distinct, non-empty reviewer IDs")

    dimensions = ("relevance", "readability", "coherence", "task_fulfilment")
    candidate_scores = [[] for _ in samples]
    parent_scores = [[] for _ in samples]
    for reviewer in reviewers:
        ratings = reviewer.get("ratings")
        if not isinstance(ratings, list) or len(ratings) != len(samples):
            raise ValueError("each reviewer must score every sample")
        seen_indices = set()
        for rating in ratings:
            if not isinstance(rating, dict):
                raise ValueError("review ratings must be objects")
            sample_index = rating.get("sample_index")
            if type(sample_index) is not int or sample_index < 0 or sample_index >= len(samples) or sample_index in seen_indices:
                raise ValueError("review ratings must reference each sample exactly once")
            seen_indices.add(sample_index)
            candidate = rating.get("candidate")
            if not isinstance(candidate, dict):
                raise ValueError("every sample requires candidate ratings")
            if candidate.get("critical_failure") is not False:
                raise ValueError("parent review contains an unresolved candidate critical failure")
            candidate_values = []
            for dimension in dimensions:
                score = candidate.get(dimension)
                if type(score) not in (int, float) or not 1 <= score <= 5:
                    raise ValueError(f"every candidate sample needs a 1-5 {dimension} score")
                candidate_values.append(float(score))
            candidate_scores[sample_index].append(sum(candidate_values) / len(candidate_values))

            if samples[sample_index].get("parent_output") is not None:
                parent = rating.get("parent")
                if not isinstance(parent, dict):
                    raise ValueError("later-round samples require parent checkpoint ratings")
                if parent.get("critical_failure") is not False:
                    raise ValueError("parent output has an unresolved critical failure")
                parent_values = []
                for dimension in dimensions:
                    score = parent.get(dimension)
                    if type(score) not in (int, float) or not 1 <= score <= 5:
                        raise ValueError(f"every parent sample needs a 1-5 {dimension} score")
                    parent_values.append(float(score))
                parent_scores[sample_index].append(sum(parent_values) / len(parent_values))
        if seen_indices != set(range(len(samples))):
            raise ValueError("each reviewer must score every sample exactly once")

    passed = sum(
        1 for scores in candidate_scores
        if scores and sum(scores) / len(scores) >= 4.0
    )
    if passed / len(samples) < 0.8:
        raise ValueError("candidate does not meet the 80% absolute sample acceptance threshold")

    targeted_deltas = []
    for index, sample in enumerate(samples):
        candidate_average = sum(candidate_scores[index]) / len(candidate_scores[index])
        if sample.get("parent_output") is not None:
            parent_average = sum(parent_scores[index]) / len(parent_scores[index])
            if sample.get("track") == "anchor" and candidate_average < parent_average - 0.5:
                raise ValueError("candidate regresses by more than 0.5 on a stable anchor prompt")
            if sample.get("track") == "targeted":
                targeted_deltas.append(candidate_average - parent_average)
    has_parent = any(sample.get("parent_output") is not None for sample in samples)
    if has_parent and not targeted_deltas:
        raise ValueError("later-round held-out suite must include targeted prompts for measured improvement")
    if targeted_deltas and sum(targeted_deltas) / len(targeted_deltas) < 0.25:
        raise ValueError("candidate did not improve the targeted skills by the required 0.25 average points")
    return payload
