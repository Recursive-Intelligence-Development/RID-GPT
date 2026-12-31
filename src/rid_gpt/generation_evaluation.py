"""Prompt-based generation evaluation and human-readable quality reports."""

import json
import math
from pathlib import Path

from .generation import generate
from .tokenizer import ByteTokenizer


def _distinct_ngram_ratio(tokens, n):
    if len(tokens) < n:
        return 1.0
    grams = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams)


def evaluate_prompts(model, prompts, *, max_new_tokens=96, output_path=None):
    if not isinstance(prompts, (list, tuple)) or not prompts:
        raise ValueError("prompts must be a non-empty list of strings")
    if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
        raise ValueError("every prompt must be a non-empty string")
    if type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    tokenizer = ByteTokenizer()
    samples = []
    for prompt in prompts:
        generated = generate(model, tokenizer.encode(prompt), max_new_tokens)
        continuation = generated[len(tokenizer.encode(prompt)):]
        samples.append({
            "prompt": prompt,
            "completion": tokenizer.decode(continuation),
            "generated_bytes": len(continuation),
            "distinct_1": _distinct_ngram_ratio(continuation, 1),
            "distinct_2": _distinct_ngram_ratio(continuation, 2),
            "repetition_rate_3gram": 1.0 - _distinct_ngram_ratio(continuation, 3),
        })
    report = {
        "format": "rid-gpt-generation-evaluation-v1",
        "model_config": model.config.to_dict(),
        "max_new_tokens": max_new_tokens,
        "prompt_count": len(samples),
        "mean_distinct_1": sum(x["distinct_1"] for x in samples) / len(samples),
        "mean_distinct_2": sum(x["distinct_2"] for x in samples) / len(samples),
        "mean_repetition_rate_3gram": sum(x["repetition_rate_3gram"] for x in samples) / len(samples),
        "samples": samples,
        "limitations": [
            "Diversity metrics do not measure factuality, coherence, instruction following or usefulness.",
            "Human review on task-specific criteria is required before capability claims.",
        ],
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(path)
    return report
