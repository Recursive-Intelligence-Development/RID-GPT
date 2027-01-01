"""Run a resumable subject experiment using a measured runtime budget."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-minutes", type=float, default=95)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--pilot-steps", type=int, default=30)
    parser.add_argument("--chunk-steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--model-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.0004)
    parser.add_argument("--initialize-from", help="Warm-start the first chunk from an accepted checkpoint")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    report = checkpoint.with_suffix(checkpoint.suffix + ".training.json")
    progress_path = checkpoint.with_suffix(".progress.json")
    log_path = checkpoint.with_suffix(".training.log")
    started = time.monotonic()
    budget_seconds = args.max_minutes * 60
    completed_steps = 0
    measured_seconds_per_step = None
    chunks = []
    first = True

    while completed_steps < args.max_steps:
        elapsed = time.monotonic() - started
        remaining = budget_seconds - elapsed
        if remaining <= 45:
            break
        if first:
            steps = min(args.pilot_steps, args.max_steps - completed_steps)
        else:
            # Reserve 45 seconds for checkpoint/report flush and artifact upload.
            affordable = max(1, int((remaining - 45) / max(measured_seconds_per_step, 0.001)))
            steps = min(args.chunk_steps, affordable, args.max_steps - completed_steps)
        command = [
            "rid-gpt-train", "--text", args.text, "--checkpoint", str(checkpoint),
            "--experiment-name", args.experiment_name, "--steps", str(steps),
            "--batch-size", str(args.batch_size), "--context-length", str(args.context_length),
            "--model-dim", str(args.model_dim), "--heads", str(args.heads),
            "--layers", str(args.layers), "--learning-rate", str(args.learning_rate),
            "--validation-fraction", "0.1", "--evaluation-batches", "8",
            "--seed", str(args.seed),
        ]
        if first and args.initialize_from:
            command.extend(["--initialize-from", args.initialize_from])
        if not first:
            command.append("--resume")
        chunk_started = time.monotonic()
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        chunk_elapsed = max(time.monotonic() - chunk_started, 0.001)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n=== chunk {len(chunks)+1} steps={steps} resume={not first} ===\n")
            log.write(result.stdout)
        print(result.stdout, flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)
        completed_steps += steps
        measured_seconds_per_step = chunk_elapsed / steps
        chunk = {
            "chunk": len(chunks) + 1,
            "steps": steps,
            "elapsed_seconds": round(chunk_elapsed, 3),
            "seconds_per_step": round(measured_seconds_per_step, 6),
        }
        if report.exists():
            current = json.loads(report.read_text(encoding="utf-8"))
            chunk["validation_loss"] = current.get("validation_loss")
            chunk["validation_perplexity"] = current.get("validation_perplexity")
            chunk_report = checkpoint.with_name(
                f"{checkpoint.stem}.chunk-{len(chunks)+1:03d}.training.json"
            )
            shutil.copy2(report, chunk_report)
            chunk["report"] = str(chunk_report)
        chunks.append(chunk)
        progress = {
            "format": "rid-gpt-adaptive-training-progress-v1",
            "experiment_name": args.experiment_name,
            "seed": args.seed,
            "max_minutes": args.max_minutes,
            "max_steps": args.max_steps,
            "steps_completed": completed_steps,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "measured_seconds_per_step": measured_seconds_per_step,
            "chunks": chunks,
            "checkpoint": str(checkpoint),
            "training_log": str(log_path),
            "parent_checkpoint": args.initialize_from,
        }
        progress_path.write_text(json.dumps(progress, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        first = False
        print(
            f"adaptive-progress: {completed_steps}/{args.max_steps} steps; "
            f"{measured_seconds_per_step:.4f}s/step; "
            f"{max(0, budget_seconds-(time.monotonic()-started)):.1f}s budget remains",
            flush=True,
        )

    if not report.exists():
        raise SystemExit("training did not produce a report")
    progress = {
        "format": "rid-gpt-adaptive-training-progress-v1",
        "experiment_name": args.experiment_name,
        "seed": args.seed,
        "max_minutes": args.max_minutes,
        "max_steps": args.max_steps,
        "steps_completed": completed_steps,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "measured_seconds_per_step": measured_seconds_per_step,
        "budget_exhausted": completed_steps < args.max_steps,
        "chunks": chunks,
        "checkpoint": str(checkpoint),
        "training_log": str(log_path),
        "parent_checkpoint": args.initialize_from,
    }
    progress_path.write_text(json.dumps(progress, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(progress, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
