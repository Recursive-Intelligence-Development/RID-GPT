import json

from rid_v3.optim import Adam

from rid_gpt import GPTConfig, GPTLanguageModel
from rid_gpt.checkpoint import load_training_checkpoint, save_training_checkpoint
from rid_gpt.generation_evaluation import evaluate_prompts
from rid_gpt.runs import TrainingRun
from rid_gpt.training import train


def _model():
    return GPTLanguageModel(GPTConfig(
        context_length=4, model_dim=8, heads=2, layers=1,
        feedforward_dim=16, memory_limit_bytes=64 * 1024 * 1024, seed=23,
    ))


def _weights(model):
    return [p.tensor.to_flat_list() for p in model.parameters()]


def test_resumed_adam_training_matches_uninterrupted_training(tmp_path):
    text = ("RID builds models and learns language. " * 30)
    full = _model()
    full_optimizer = Adam(full.parameters(), learning_rate=0.001)
    train(full, text, steps=4, batch_size=2, seed=7, optimizer=full_optimizer)

    partial = _model()
    partial_optimizer = Adam(partial.parameters(), learning_rate=0.001)
    train(partial, text, steps=2, batch_size=2, seed=7, optimizer=partial_optimizer)
    checkpoint = tmp_path / "resume.json"
    metadata = {"seed": 7, "hyperparameters": {"batch_size": 2}}
    save_training_checkpoint(
        partial, partial_optimizer, checkpoint,
        global_step=partial_optimizer.step_count, run_metadata=metadata,
    )
    restored, restored_optimizer, step, restored_metadata = load_training_checkpoint(checkpoint)
    assert step == 2
    assert restored_metadata == metadata
    train(
        restored, text, steps=2, batch_size=2, seed=7,
        optimizer=restored_optimizer, start_step=step,
    )
    assert _weights(restored) == _weights(full)
    assert restored_optimizer.step_count == full_optimizer.step_count == 4


def test_prompt_evaluation_writes_samples_and_diversity_metrics(tmp_path):
    model = _model()
    report_path = tmp_path / "generation.json"
    report = evaluate_prompts(
        model, ["RID learns", "A language model"], max_new_tokens=8,
        output_path=report_path,
    )
    saved = json.loads(report_path.read_text())
    assert saved["prompt_count"] == 2
    assert len(saved["samples"]) == 2
    assert "mean_distinct_2" in saved
    assert "limitations" in saved
    assert report["samples"] == saved["samples"]


def test_training_run_rejects_resume_metadata_mismatch(tmp_path):
    corpus = b"some reproducible corpus"
    config = {"context_length": 4}
    hyper = {"batch_size": 2}
    run = TrainingRun(
        tmp_path / "run", corpus_bytes=corpus, config=config,
        hyperparameters=hyper, seed=5,
    )
    run.log(1, train_loss=3.2)
    run.finish(global_step=1)
    assert json.loads((tmp_path / "run" / "run.json").read_text())["summary"]["global_step"] == 1
    TrainingRun(
        tmp_path / "run", corpus_bytes=corpus, config=config,
        hyperparameters=hyper, seed=5, resume=True,
    )
