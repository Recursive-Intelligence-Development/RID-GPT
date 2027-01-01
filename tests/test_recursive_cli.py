import hashlib
import json
import sys

from rid_gpt.checkpoint import load_training_checkpoint, save_checkpoint
from rid_gpt.cli import train_main
from rid_gpt.config import GPTConfig
from rid_gpt.model import GPTLanguageModel
from rid_gpt.recursive_cli import _load_prompts


def test_prompt_loader_requires_ten_and_preserves_tracks(tmp_path):
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps({
        "prompts": [
            {
                "id": f"p-{index}",
                "topic": "fractions",
                "track": "targeted" if index < 5 else "anchor",
                "prompt": f"Question {index}?",
            }
            for index in range(10)
        ]
    }), encoding="utf-8")
    prompts = _load_prompts(path)
    assert len(prompts) == 10
    assert prompts[0]["track"] == "targeted"
    assert prompts[-1]["track"] == "anchor"


def test_prompt_loader_rejects_short_evaluation_suite(tmp_path):
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps(["Only one prompt"]), encoding="utf-8")
    try:
        _load_prompts(path)
    except ValueError as exc:
        assert "at least 10" in str(exc)
    else:
        raise AssertionError("short held-out suite should be rejected")


def test_train_cli_warm_starts_parent_weights_with_fresh_adam_state(tmp_path, monkeypatch):
    parent = tmp_path / "parent.json"
    parent_model = GPTLanguageModel(GPTConfig(
        context_length=4,
        model_dim=8,
        heads=2,
        layers=1,
        feedforward_dim=16,
        seed=17,
    ))
    save_checkpoint(parent_model, parent)

    corpus = tmp_path / "corpus.txt"
    corpus.write_text(("Repeatable language training data with enough variation. " * 30), encoding="utf-8")
    candidate = tmp_path / "candidate.json"
    argv = [
        "rid-gpt-train",
        "--text", str(corpus),
        "--checkpoint", str(candidate),
        "--experiment-name", "recursive-warm-start-test",
        "--steps", "2",
        "--batch-size", "1",
        "--context-length", "4",
        "--model-dim", "8",
        "--heads", "2",
        "--layers", "1",
        "--learning-rate", "0.001",
        "--seed", "29",
        "--initialize-from", str(parent),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    train_main()

    model, optimizer, state = load_training_checkpoint(candidate)
    assert optimizer.step_count == 2
    assert model.config.seed == 29
    assert state["parent_checkpoint_sha256"] == hashlib.sha256(parent.read_bytes()).hexdigest()
    assert state["initialization"] == "warm_start_weights_new_optimizer"
    assert state["steps_completed"] == 2
