"""Deterministic generated-text metrics and review prompts."""

from collections import Counter
import math

from .generation import generate


def _ngrams(tokens, n):
    return [tuple(tokens[index:index + n]) for index in range(max(0, len(tokens) - n + 1))]


def text_metrics(text):
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    tokens = list(text.encode("utf-8"))
    if not tokens:
        return {"bytes": 0, "distinct_1": 0.0, "distinct_2": 0.0,
                "repeated_4gram_fraction": 0.0, "byte_entropy_bits": 0.0}
    frequencies = Counter(tokens)
    entropy = -sum((count / len(tokens)) * math.log2(count / len(tokens))
                   for count in frequencies.values())
    uni, bi, four = _ngrams(tokens, 1), _ngrams(tokens, 2), _ngrams(tokens, 4)
    repeated = 0.0 if not four else 1.0 - len(set(four)) / len(four)
    return {
        "bytes": len(tokens),
        "distinct_1": len(set(uni)) / max(1, len(uni)),
        "distinct_2": len(set(bi)) / max(1, len(bi)),
        "repeated_4gram_fraction": repeated,
        "byte_entropy_bits": entropy,
    }


def evaluate_prompts(
    model, prompts, *, max_new_tokens=160, temperature=0.8, top_k=40, seed=17,
):
    if not isinstance(prompts, list) or not prompts or any(not isinstance(p, str) or not p.strip() for p in prompts):
        raise ValueError("prompts must be a non-empty list of non-empty strings")
    tokenizer = model.tokenizer
    results = []
    for index, prompt in enumerate(prompts):
        prompt_ids = tokenizer.encode(prompt)
        output = generate(
            model, prompt_ids, max_new_tokens=max_new_tokens,
            temperature=temperature, top_k=top_k, seed=seed + index,
        )
        generated = tokenizer.decode(output[len(prompt_ids):])
        results.append({
            "prompt": prompt,
            "generated_text": generated,
            "metrics": text_metrics(generated),
        })
    return {
        "format": "rid-gpt-generation-evaluation-v2",
        "max_new_tokens": max_new_tokens,
        "decoding": {"strategy": "greedy" if temperature == 0 else "top-k",
                     "temperature": temperature, "top_k": top_k, "seed": seed},
        "samples": results,
        "human_review_checklist": [
            "Does the continuation remain relevant to the prompt?",
            "Are sentences grammatical and readable?",
            "Does it repeat phrases or collapse into loops?",
            "Are statements coherent and internally consistent?",
            "Are factual claims supportable by the supplied context?",
        ],
        "interpretation": "Automated diversity/repetition metrics are diagnostics only; they do not score meaning, factuality, or overall quality.",
    }
