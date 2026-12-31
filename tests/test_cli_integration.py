import json

import pytest
from rid_v3.optim import Adam

from rid_gpt import cli
from rid_gpt.checkpoint import load_training_checkpoint, save_training_checkpoint
from rid_gpt.model import GPTLanguageModel
from rid_gpt.config import GPTConfig
from rid_gpt.training import train


def _model():
    return GPTLanguageModel(GPTConfig(
        context_length=4, model_dim=8, heads=2, layers=1,
        feedforward_dim=16, memory_limit_bytes=64 * 1024 * 1024, seed=23,
    ))


def _weights(model):
    return [p.tensor.to_flat_list() for p in model.parameters()]


def _train_args(corpus, checkpoint, run_dir, *extra):
    return [
        "--text", str(corpus), "--checkpoint", str(checkpoint),
        "--run-dir", str(run_dir), "--steps", "2", "--batch-size", "1",
        "--context-length", "4", "--model-dim", "8", "--heads", "2",
        "--layers", "1", "--learning-rate", "0.001",
        "--validation-fraction", "0.2", "--evaluation-batches", "1",
        "--checkpoint-every", "1", "--seed", "7", *extra,
    ]


def test_checkpoint_restores_all_adam_hyperparameters_and_moments(tmp_path):
    text = "RID trains small language models. " * 20
    model = _model()
    optimizer = Adam(model.parameters(), 0.0007, beta1=0.8, beta2=0.98, epsilon=1e-7)
    train(model, text, steps=2, batch_size=1, seed=9, optimizer=optimizer)
    path = tmp_path / "training.json"
    save_training_checkpoint(model, optimizer, path, global_step=2, run_metadata={"corpus": "abc"})

    restored, restored_optimizer, step, metadata = load_training_checkpoint(path)
    assert step == optimizer.step_count == 2
    assert metadata == {"corpus": "abc"}
    assert restored_optimizer.learning_rate == optimizer.learning_rate
    assert restored_optimizer.beta1 == optimizer.beta1
    assert restored_optimizer.beta2 == optimizer.beta2
    assert restored_optimizer.epsilon == optimizer.epsilon
    assert restored_optimizer._first_moment == {
        id(p): optimizer._first_moment[id(q)]
        for p, q in zip(restored_optimizer.parameters, optimizer.parameters, strict=True)
    }
    assert restored_optimizer._second_moment == {
        id(p): optimizer._second_moment[id(q)]
        for p, q in zip(restored_optimizer.parameters, optimizer.parameters, strict=True)
    }
    assert _weights(restored) == _weights(model)


@pytest.mark.parametrize("corruption", ["invalid-json", "wrong-step", "boolean-step", "short-moment", "nan-moment"])
def test_training_checkpoint_corruption_is_rejected(tmp_path, corruption):
    model = _model()
    optimizer = Adam(model.parameters(), 0.001)
    path = tmp_path / "checkpoint.json"
    save_training_checkpoint(model, optimizer, path, global_step=0, run_metadata={})
    if corruption == "invalid-json":
        path.write_text("{not json", encoding="utf-8")
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if corruption == "wrong-step":
            payload["global_step"] = 1
        elif corruption == "boolean-step":
            payload["optimizer"]["step_count"] = True
        elif corruption == "short-moment":
            payload["optimizer"]["moments"][0]["first"] = []
        elif corruption == "nan-moment":
            payload["optimizer"]["moments"][0]["first"][0] = float("nan")
        path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_training_checkpoint(path)


def test_cli_train_resume_recovers_metrics_and_runs_generate_evaluate(tmp_path, capsys):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(("RID develops useful models and tests them. " * 20), encoding="utf-8")
    checkpoint = tmp_path / "model.training.json"
    run_dir = tmp_path / "run"

    cli.main(["train", *_train_args(corpus, checkpoint, run_dir)])
    assert checkpoint.is_file()
    assert (tmp_path / "model.training.inference.json").is_file()
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert manifest["summary"]["global_step"] == 2

    # Simulate metrics written after the last durable checkpoint but before a crash.
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"step": 3, "train_loss": 999.0}) + "\n")

    cli.main(["train", *_train_args(corpus, checkpoint, run_dir, "--resume", "--steps", "1")])
    records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [record["step"] for record in records] == [1, 2, 3]
    assert all(isinstance(record["train_loss"], float) for record in records)
    assert all("validation_loss" in record for record in records)
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert manifest["summary"]["global_step"] == 3

    prompts = tmp_path / "prompts.txt"
    prompts.write_text("RID learns\nA model can\n", encoding="utf-8")
    held_out = tmp_path / "held-out.txt"
    held_out.write_text("A separate held out corpus. " * 10, encoding="utf-8")
    report = tmp_path / "evaluation.json"
    cli.main([
        "evaluate", "--checkpoint", str(tmp_path / "model.training.inference.json"),
        "--text", str(held_out), "--prompts", str(prompts),
        "--output", str(report), "--batch-size", "1", "--batches", "1",
        "--max-new-tokens", "4",
    ])
    assert json.loads(report.read_text())["generation"]["prompt_count"] == 2

    cli.main([
        "generate", "--checkpoint", str(tmp_path / "model.training.inference.json"),
        "--prompt", "RID", "--tokens", "4",
    ])
    assert "RID" in capsys.readouterr().out



def test_cli_writes_step_zero_recovery_checkpoint_before_training(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Recovery is important. " * 30, encoding="utf-8")
    checkpoint = tmp_path / "recover.json"
    run_dir = tmp_path / "run"

    def interrupt_before_first_update(*args, **kwargs):
        model, optimizer, step, metadata = load_training_checkpoint(checkpoint)
        assert step == 0
        assert optimizer.step_count == 0
        raise KeyboardInterrupt()

    monkeypatch.setattr(cli, "train", interrupt_before_first_update)
    with pytest.raises(KeyboardInterrupt):
        cli.train_main(_train_args(corpus, checkpoint, run_dir))
    assert checkpoint.is_file()
