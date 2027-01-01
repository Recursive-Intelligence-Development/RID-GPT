"""Execute one verified recursive capability-development training cycle."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from rid_gpt.recursive_training import (
    REVIEW_FORMAT,
    build_recursive_corpus,
    load_reviewed_corrections,
    sha256_file,
    validate_parent_acceptance,
)


ROOT = Path(__file__).resolve().parents[1]


def _load_prompts(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("prompts")
    if not isinstance(payload, list) or len(payload) < 10:
        raise ValueError("at least 10 fixed held-out prompts are required")
    prompts = []
    seen_ids = set()
    for index, item in enumerate(payload, 1):
        if isinstance(item, str):
            record = {"id": f"prompt-{index:03d}", "prompt": item, "track": "anchor", "topic": "general"}
        elif isinstance(item, dict):
            record = {
                "id": item.get("id", f"prompt-{index:03d}"),
                "prompt": item.get("prompt"),
                "track": item.get("track", "anchor"),
                "topic": item.get("topic", "general"),
            }
        else:
            raise ValueError("each held-out prompt must be text or an object")
        if not isinstance(record["id"], str) or not record["id"].strip():
            raise ValueError(f"prompt {index} requires a non-empty id")
        if record["id"] in seen_ids:
            raise ValueError(f"duplicate held-out prompt id: {record['id']}")
        if not isinstance(record["prompt"], str) or not record["prompt"].strip():
            raise ValueError(f"prompt {index} requires non-empty prompt text")
        if record["track"] not in {"targeted", "anchor"}:
            raise ValueError("prompt track must be 'targeted' or 'anchor'")
        if not isinstance(record["topic"], str) or not record["topic"].strip():
            raise ValueError(f"prompt {index} requires a topic")
        seen_ids.add(record["id"])
        prompts.append({
            "id": record["id"],
            "prompt": record["prompt"].strip(),
            "track": record["track"],
            "topic": record["topic"].strip(),
        })
    return prompts


def _write_review_template(path: Path, round_number: int, checkpoint_hash: str,
                           samples: list[dict], has_parent: bool) -> None:
    def empty_score():
        return {
            "relevance": None,
            "readability": None,
            "coherence": None,
            "task_fulfilment": None,
            "critical_failure": False,
            "evidence": "",
        }

    reviewers = []
    for reviewer_number in range(1, 3):
        ratings = []
        for index, sample in enumerate(samples):
            rating = {
                "sample_index": index,
                "candidate": empty_score(),
            }
            if has_parent:
                rating["parent"] = empty_score()
            ratings.append(rating)
        reviewers.append({
            "reviewer_id": "",
            "ratings": ratings,
        })
    payload = {
        "format": REVIEW_FORMAT,
        "round": round_number,
        "candidate_checkpoint_sha256": checkpoint_hash,
        "instructions": (
            "Two independent reviewers must score every candidate sample. For later rounds, "
            "also score the parent output. Judge correctness and task fulfilment, not fluency alone. "
            "Set decision to 'accept' only after targeted-skill improvement, anchor-skill retention, "
            "the absolute quality threshold, and all critical-failure checks pass."
        ),
        "decision": "pending",
        "reviewers": reviewers,
        "samples": samples,
        "next_round_corrections_file": "corrections-for-next-round.json",
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one measured, review-gated recursive capability-development training cycle"
    )
    parser.add_argument("--base-corpus", required=True)
    parser.add_argument("--prompts", required=True, help="At least 10 fixed held-out prompts")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--corrections", help="Approved corrections from the previous round")
    parser.add_argument("--parent-checkpoint", help="Accepted checkpoint from the previous round")
    parser.add_argument("--parent-review", help="Two-reviewer acceptance record for --parent-checkpoint")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--max-minutes", type=float, default=95)
    parser.add_argument("--pilot-steps", type=int, default=30)
    parser.add_argument("--chunk-steps", type=int, default=250)
    parser.add_argument("--correction-repeats", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--model-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.0004)
    parser.add_argument("--evaluation-tokens", type=int, default=192)
    args = parser.parse_args()

    if type(args.round) is not int or args.round < 1:
        parser.error("--round must be a positive integer")
    if args.parent_checkpoint and not args.parent_review:
        parser.error("--parent-review is required when --parent-checkpoint is supplied")
    if args.parent_review and not args.parent_checkpoint:
        parser.error("--parent-checkpoint is required when --parent-review is supplied")

    base_path = Path(args.base_corpus)
    prompts_path = Path(args.prompts)
    output_dir = Path(args.output_dir)
    if not base_path.is_file() or not prompts_path.is_file():
        parser.error("--base-corpus and --prompts must refer to existing files")
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error("--output-dir must be new or empty to preserve prior cycle evidence")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        prompt_records = _load_prompts(prompts_path)
        held_out_prompts = [item["prompt"] for item in prompt_records]
        corrections = load_reviewed_corrections(args.corrections, held_out_prompts) if args.corrections else []
        parent_hash = None
        if args.parent_checkpoint:
            parent_path = Path(args.parent_checkpoint)
            if not parent_path.is_file():
                parser.error("--parent-checkpoint does not exist")
            validate_parent_acceptance(args.parent_review, parent_path)
            parent_hash = sha256_file(parent_path)

        corpus, corpus_manifest = build_recursive_corpus(
            base_path.read_text(encoding="utf-8"),
            corrections,
            seed=args.seed,
            correction_repeats=args.correction_repeats,
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    corpus_path = output_dir / "recursive-training-corpus.txt"
    corpus_path.write_text(corpus, encoding="utf-8")
    corpus_manifest.update({
        "base_corpus_path": str(base_path),
        "base_corpus_file_sha256": sha256_file(base_path),
        "correction_file_sha256": sha256_file(args.corrections) if args.corrections else None,
        "round": args.round,
    })
    manifest_path = output_dir / "corpus-manifest.json"
    manifest_path.write_text(json.dumps(corpus_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    prompts_path_out = output_dir / "held-out-prompts.json"
    prompts_path_out.write_text(
        json.dumps([item["prompt"] for item in prompt_records], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    prompt_metadata_path = output_dir / "held-out-prompt-metadata.json"
    prompt_metadata_path.write_text(
        json.dumps(prompt_records, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    checkpoint_path = output_dir / f"rid-gpt-recursive-round-{args.round:03d}.json"

    parent_evaluation_path = None
    if args.parent_checkpoint:
        parent_evaluation_path = output_dir / "parent-held-out-evaluation.json"
        subprocess.run([
            "rid-gpt-evaluate",
            "--checkpoint", args.parent_checkpoint,
            "--prompts", str(prompts_path_out),
            "--output", str(parent_evaluation_path),
            "--tokens", str(args.evaluation_tokens),
        ], cwd=ROOT, check=True)

    adaptive_runner = ROOT / "scripts" / "run_adaptive_subject_training.py"
    command = [
        sys.executable, str(adaptive_runner),
        "--text", str(corpus_path),
        "--checkpoint", str(checkpoint_path),
        "--experiment-name", f"rid-recursive-round-{args.round:03d}",
        "--seed", str(args.seed),
        "--max-minutes", str(args.max_minutes),
        "--max-steps", str(args.steps),
        "--pilot-steps", str(args.pilot_steps),
        "--chunk-steps", str(args.chunk_steps),
        "--batch-size", str(args.batch_size),
        "--context-length", str(args.context_length),
        "--model-dim", str(args.model_dim),
        "--heads", str(args.heads),
        "--layers", str(args.layers),
        "--learning-rate", str(args.learning_rate),
    ]
    if args.parent_checkpoint:
        command.extend(["--initialize-from", args.parent_checkpoint])
    subprocess.run(command, cwd=ROOT, check=True)

    evaluation_path = output_dir / "candidate-held-out-evaluation.json"
    subprocess.run([
        "rid-gpt-evaluate",
        "--checkpoint", str(checkpoint_path),
        "--prompts", str(prompts_path_out),
        "--output", str(evaluation_path),
        "--tokens", str(args.evaluation_tokens),
    ], cwd=ROOT, check=True)

    candidate_evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    parent_evaluation = (
        json.loads(parent_evaluation_path.read_text(encoding="utf-8"))
        if parent_evaluation_path else None
    )
    samples = []
    for index, item in enumerate(candidate_evaluation["samples"]):
        prompt_meta = prompt_records[index]
        samples.append({
            **prompt_meta,
            "candidate_output": item["generated_text"],
            "candidate_metrics": item["metrics"],
            "parent_output": parent_evaluation["samples"][index]["generated_text"] if parent_evaluation else None,
            "parent_metrics": parent_evaluation["samples"][index]["metrics"] if parent_evaluation else None,
        })

    checkpoint_hash = sha256_file(checkpoint_path)
    review_path = output_dir / "human-review.json"
    _write_review_template(review_path, args.round, checkpoint_hash, samples, bool(parent_evaluation))

    cycle_report = {
        "format": "rid-gpt-recursive-cycle-v1",
        "round": args.round,
        "method": "measured weakness analysis, verified correction, stable replay, warm-started successor training",
        "parent_checkpoint_sha256": parent_hash,
        "candidate_checkpoint_sha256": checkpoint_hash,
        "base_corpus_sha256": corpus_manifest["base_corpus_sha256"],
        "training_corpus_sha256": corpus_manifest["corpus_sha256"],
        "correction_ids": corpus_manifest["correction_ids"],
        "prompts_sha256": hashlib.sha256(prompts_path_out.read_bytes()).hexdigest(),
        "parent_evaluation_sha256": sha256_file(parent_evaluation_path) if parent_evaluation_path else None,
        "candidate_evaluation_sha256": sha256_file(evaluation_path),
        "checkpoint": str(checkpoint_path),
        "review_template": str(review_path),
        "status": "awaiting_independent_human_review",
        "checkpoint_promoted": False,
        "next_cycle": (
            "Review parent/candidate outputs independently, retain only verified corrections, "
            "and warm-start the next cycle only from an accepted candidate."
        ),
    }
    (output_dir / "recursive-cycle-report.json").write_text(
        json.dumps(cycle_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(cycle_report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
