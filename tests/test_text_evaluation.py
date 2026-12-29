from rid_gpt import GPTConfig, GPTLanguageModel
from rid_gpt.text_evaluation import evaluate_prompts, text_metrics


def test_text_metrics_are_bounded_and_detect_repetition():
    metrics = text_metrics("abababababab")
    assert metrics["bytes"] == 12
    assert 0 <= metrics["distinct_1"] <= 1
    assert 0 <= metrics["distinct_2"] <= 1
    assert metrics["repeated_4gram_fraction"] > 0


def test_prompt_evaluation_is_reproducible():
    model = GPTLanguageModel(GPTConfig(
        context_length=4, model_dim=8, heads=2, layers=1,
        feedforward_dim=16, memory_limit_bytes=32 * 1024 * 1024,
    ))
    first = evaluate_prompts(model, ["Once upon a time"], max_new_tokens=8)
    second = evaluate_prompts(model, ["Once upon a time"], max_new_tokens=8)
    assert first == second
    assert len(first["samples"]) == 1
    assert first["decoding"] == {
        "strategy": "top-k", "temperature": 0.8, "top_k": 40, "seed": 17,
    }
    assert first["human_review_checklist"]
