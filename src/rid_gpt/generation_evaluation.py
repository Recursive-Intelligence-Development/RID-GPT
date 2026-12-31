"""Prompt-based generation evaluation and human-readable quality reports."""

import json
import math
import re
from collections import Counter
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



def evaluate_reference_benchmark(model, cases, *, max_new_tokens=96):
    """Score fixed prompt/reference cases with transparent lexical and term metrics."""
    if not isinstance(cases, (list, tuple)) or not cases:
        raise ValueError("benchmark cases must be a non-empty list")
    tokenizer = ByteTokenizer()
    samples = []
    for index, case in enumerate(cases):
        if not isinstance(case, dict) or not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
            raise ValueError(f"benchmark case {index} requires a non-empty prompt")
        if not isinstance(case.get("reference"), str) or not case["reference"].strip():
            raise ValueError(f"benchmark case {index} requires a non-empty reference")
        required = case.get("required_terms", [])
        if not isinstance(required, list) or any(not isinstance(term, str) or not term.strip() for term in required):
            raise ValueError(f"benchmark case {index} required_terms must be non-empty strings")
        prompt = case["prompt"]
        generated = generate(model, tokenizer.encode(prompt), max_new_tokens)
        completion = tokenizer.decode(generated[len(tokenizer.encode(prompt)):])
        predicted_tokens = re.findall(r"[a-z0-9]+", completion.casefold())
        reference_tokens = re.findall(r"[a-z0-9]+", case["reference"].casefold())
        predicted_counts, reference_counts = Counter(predicted_tokens), Counter(reference_tokens)
        overlap = sum((predicted_counts & reference_counts).values())
        precision = overlap / len(predicted_tokens) if predicted_tokens else 0.0
        recall = overlap / len(reference_tokens) if reference_tokens else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if precision + recall else 0.0
        normalized_completion = " ".join(predicted_tokens)
        normalized_reference = " ".join(reference_tokens)
        term_hits = [term for term in required if term.casefold() in completion.casefold()]
        samples.append({
            "id": case.get("id", str(index + 1)),
            "category": case.get("category", "general"),
            "prompt": prompt,
            "reference": case["reference"],
            "criteria": case.get("criteria", ""),
            "completion": completion,
            "token_precision": precision,
            "token_recall": recall,
            "token_f1": f1,
            "normalized_exact_match": normalized_completion == normalized_reference,
            "required_terms": required,
            "matched_required_terms": term_hits,
            "required_term_recall": len(term_hits) / len(required) if required else None,
        })
    return {
        "format": "rid-gpt-reference-benchmark-v1",
        "model_config": model.config.to_dict(),
        "max_new_tokens": max_new_tokens,
        "case_count": len(samples),
        "mean_token_f1": sum(sample["token_f1"] for sample in samples) / len(samples),
        "normalized_exact_match_rate": sum(sample["normalized_exact_match"] for sample in samples) / len(samples),
        "mean_required_term_recall": (
            sum(sample["required_term_recall"] for sample in samples if sample["required_term_recall"] is not None)
            / sum(sample["required_term_recall"] is not None for sample in samples)
            if any(sample["required_term_recall"] is not None for sample in samples) else None
        ),
        "samples": samples,
        "limitations": [
            "Lexical overlap and required-term recall are not semantic correctness metrics.",
            "Reference wording can penalize valid alternative answers.",
            "Human scoring against each case's criteria is required for factuality, coherence and usefulness.",
        ],
    }
