"""Run paired-seed random, easy-to-hard, and RCW-weaving pilot experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from rid_gpt.checkpoint import save_checkpoint
from rid_gpt.config import GPTConfig
from rid_gpt.generation import generate
from rid_gpt.model import GPTLanguageModel
from rid_gpt.tokenizer import ByteTokenizer
from rid_gpt.training import train


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _first_integer(text: str) -> int | None:
    match = re.search(r"[-+]?\d+", text)
    return int(match.group(0)) if match else None


def score_answer(generated_text: str, expected_answer: str) -> bool:
    expected = _first_integer(expected_answer)
    actual = _first_integer(generated_text)
    return expected is not None and actual == expected


def evaluate_checkpoint(model: GPTLanguageModel, prompts: list[dict], *, max_new_tokens: int) -> dict:
    tokenizer = ByteTokenizer()
    results = []
    for item in prompts:
        prompt_ids = tokenizer.encode(item["prompt"])
        generated_ids = generate(
            model, prompt_ids, max_new_tokens=max_new_tokens,
            temperature=0.0, seed=0,
        )
        continuation = tokenizer.decode(generated_ids[len(prompt_ids):])
        results.append({
            "id": item["id"],
            "capability": item["capability"],
            "prompt": item["prompt"],
            "expected_answer": item["expected_answer"],
            "generated": continuation,
            "correct": score_answer(continuation, item["expected_answer"]),
        })

    by_capability = {}
    for capability in sorted({item["capability"] for item in results}):
        selected = [item for item in results if item["capability"] == capability]
        by_capability[capability] = {
            "correct": sum(item["correct"] for item in selected),
            "total": len(selected),
            "accuracy": sum(item["correct"] for item in selected) / len(selected),
        }
    return {
        "by_capability": by_capability,
        "overall_correct": sum(item["correct"] for item in results),
        "overall_total": len(results),
        "overall_accuracy": sum(item["correct"] for item in results) / len(results) if results else 0.0,
        "samples": results,
        "scoring_note": "Automated first-numeric-answer match only; it does not validate reasoning steps.",
    }


def extract_seen_prompts(corpus_text: str) -> list[dict]:
    """Extract answer probes from demonstrations present in the training corpus."""
    capability_names = {
        "arith": "arithmetic",
        "frac": "fraction-operations",
        "algebra": "fractional-linear-equations",
    }
    prompts = []
    for index, block in enumerate(corpus_text.split("\\n\\n---\\n\\n")):
        match = re.search(r"^CAP=(arith|frac|algebra)\\|Q:(.*?)\\|A:(.*?)\\|W:", block, re.DOTALL)
        if match is None:
            continue
        short, problem, answer = match.groups()
        prompts.append({
            "id": f"seen-{index:03d}",
            "capability": capability_names[short],
            "prompt": f"CAP={short}|Q:{problem}|A:",
            "expected_answer": answer,
        })
    if not prompts:
        raise ValueError("training corpus contains no parseable demonstration answers")
    return prompts


def validate_dataset(data_dir: Path, manifest: dict, heldout_payload: dict) -> tuple[dict[str, bytes], list[dict]]:
    """Fail closed if any corpus or held-out data differs from its manifest."""
    if manifest.get("format") != "rid-gpt-rcw-pilot-manifest-v1":
        raise ValueError("unsupported pilot dataset manifest")
    if heldout_payload.get("format") != "rid-gpt-rcw-heldout-v1":
        raise ValueError("unsupported held-out dataset format")

    corpus_bytes = {}
    for arm in ("random", "easy_to_hard", "rcw_weave"):
        raw = (data_dir / f"{arm}.txt").read_bytes()
        if _sha256(raw) != manifest.get("corpus_sha256", {}).get(arm):
            raise ValueError(f"{arm} corpus hash does not match manifest")
        corpus_bytes[arm] = raw
    sizes = {len(raw) for raw in corpus_bytes.values()}
    if len(sizes) != 1:
        raise ValueError("experimental corpora do not have equal byte/token counts")

    prompts = heldout_payload.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("held-out prompts must be a non-empty list")
    canonical = json.dumps(prompts, sort_keys=True, ensure_ascii=False).encode("utf-8")
    if _sha256(canonical) != manifest.get("heldout_sha256"):
        raise ValueError("held-out prompt hash does not match manifest")
    return corpus_bytes, prompts


def run(args: argparse.Namespace) -> dict:
    data_dir = Path(args.data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    heldout_payload = json.loads((data_dir / "heldout.json").read_text(encoding="utf-8"))
    verified_corpora, prompts = validate_dataset(data_dir, manifest, heldout_payload)
    seed_values = [int(value) for value in args.seeds.split(",") if value.strip()]
    if not seed_values:
        raise ValueError("at least one seed is required")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = ByteTokenizer()
    experiment_results = []

    arm_values = [value.strip() for value in args.arms.split(",") if value.strip()]
    allowed_arms = {"random", "easy_to_hard", "rcw_weave"}
    if not arm_values or len(set(arm_values)) != len(arm_values) or not set(arm_values) <= allowed_arms:
        raise ValueError(f"--arms must be a non-empty unique list from {sorted(allowed_arms)}")

    for seed in seed_values:
        for arm in arm_values:
            corpus_path = data_dir / f"{arm}.txt"
            corpus_bytes = verified_corpora[arm]
            corpus_text = corpus_bytes.decode("utf-8")
            config = GPTConfig(
                context_length=args.context_length,
                model_dim=args.model_dim,
                heads=args.heads,
                layers=args.layers,
                feedforward_dim=args.model_dim * 2,
                seed=seed,
            )
            model = GPTLanguageModel(config)
            print(f"RUN_START arm={arm} seed={seed} steps={args.steps} context={args.context_length} width={args.model_dim}", flush=True)
            training_started = time.perf_counter()
            history, optimizer = train(
                model, corpus_text,
                steps=args.steps,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                seed=seed,
                log_every=max(1, args.steps // 5),
            )
            training_seconds = time.perf_counter() - training_started
            print(f"TRAINING_COMPLETE arm={arm} seed={seed} elapsed_seconds={training_seconds:.3f} steps={optimizer.step_count}", flush=True)
            seen_prompts = extract_seen_prompts(corpus_text)
            seen_evaluation = evaluate_checkpoint(
                model, seen_prompts, max_new_tokens=args.max_new_tokens,
            )
            evaluation = evaluate_checkpoint(
                model, prompts, max_new_tokens=args.max_new_tokens,
            )
            checkpoint_path = output_dir / f"{arm}-seed-{seed}.json"
            training_state = {
                "arm": arm,
                "seed": seed,
                "corpus_sha256": _sha256(corpus_bytes),
                "heldout_sha256": _sha256((data_dir / "heldout.json").read_bytes()),
                "steps_completed": optimizer.step_count,
                "training_token_budget": args.steps * args.batch_size * args.context_length,
                "ordering_seed": manifest["ordering_seed"],
            }
            save_checkpoint(
                model, checkpoint_path, optimizer=optimizer,
                training_state=training_state,
            )
            report = {
                **training_state,
                "config": config.to_dict(),
                "final_training_loss": history[-1],
                "checkpoint": str(checkpoint_path),
                "seen_evaluation": seen_evaluation,
                "heldout_evaluation": evaluation,
            }
            report_path = output_dir / f"{arm}-seed-{seed}.report.json"
            report_path.write_text(
                json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            experiment_results.append({
                "arm": arm,
                "seed": seed,
                "final_training_loss": history[-1],
                "seen_accuracy": seen_evaluation["overall_accuracy"],
                "seen_by_capability": seen_evaluation["by_capability"],
                "heldout_accuracy": evaluation["overall_accuracy"],
                "heldout_by_capability": evaluation["by_capability"],
                "checkpoint_sha256": _sha256(checkpoint_path.read_bytes()),
                "report": str(report_path),
            })
            print(
                f"arm={arm} seed={seed} steps={optimizer.step_count} "
                f"loss={history[-1]:.6f} seen_accuracy={seen_evaluation['overall_accuracy']:.3f} "
                f"heldout_accuracy={evaluation['overall_accuracy']:.3f}"
            )

    summary = {
        "format": "rid-gpt-rcw-pilot-results-v1",
        "protocol": "docs/rcw-weaving-pilot.md",
        "dataset_manifest": manifest,
        "model": {
            "context_length": args.context_length,
            "model_dim": args.model_dim,
            "heads": args.heads,
            "layers": args.layers,
            "batch_size": args.batch_size,
            "steps_per_run": args.steps,
            "learning_rate": args.learning_rate,
            "max_new_tokens": args.max_new_tokens,
        },
        "seeds": seed_values,
        "arms": arm_values,
        "experiments": experiment_results,
        "interpretation": "Exploratory pilot only. Numeric answer matching is not proof of reasoning; compare paired seeds and review explanations.",
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Saved pilot summary: {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="artifacts/rcw-pilot-data")
    parser.add_argument("--output-dir", default="artifacts/rcw-pilot-results")
    parser.add_argument("--seeds", default="17,29,41")
    parser.add_argument("--arms", default="random,easy_to_hard,rcw_weave", help="comma-separated experiment arms")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--model-dim", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.context_length, args.model_dim, args.heads, args.layers) <= 0:
        parser.error("training and model dimensions must be positive")
    run(args)


if __name__ == "__main__":
    main()
