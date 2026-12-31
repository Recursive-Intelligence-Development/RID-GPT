import json

from rid_gpt import cli
from rid_gpt.corpus import encode_conversations, load_conversation_jsonl, split_conversations
from rid_gpt.tokenizer import ByteTokenizer


def _write_dataset(path):
    records = [
        {"prompt": "What is RID?", "completion": "RID is an AI model-development framework."},
        {"prompt": "What is RIDPy?", "completion": "RIDPy implements the RID framework in Python."},
        {"messages": [
            {"role": "system", "content": "Answer clearly."},
            {"role": "user", "content": "What does reproducible mean?"},
            {"role": "assistant", "content": "A reproducible run records its data, seed and settings."},
        ]},
        {"prompt": "What is a checkpoint?", "completion": "A checkpoint stores model and optimizer state."},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    return records


def test_conversation_loader_deduplicates_and_masks_only_assistant_bytes(tmp_path):
    path = tmp_path / "conversations.jsonl"
    records = _write_dataset(path)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(records[0]) + "\n")
    loaded, stats = load_conversation_jsonl(path)
    assert len(loaded) == 4
    assert stats["duplicates_removed"] == 1
    training, validation = split_conversations(loaded, 0.25, 19)
    assert len(training) == 3 and len(validation) == 1
    text, mask = encode_conversations(training)
    assert len(mask) == len(ByteTokenizer().encode(text))
    assert any(mask)
    assert sum(mask) == sum(
        len(message["content"].encode("utf-8"))
        for record in training for message in record["messages"]
        if message["role"] == "assistant"
    )


def test_prepare_corpus_cli_writes_reproducible_split_and_manifest(tmp_path):
    source = tmp_path / "source.jsonl"
    _write_dataset(source)
    output = tmp_path / "prepared"
    cli.main([
        "prepare-corpus", "--input", str(source), "--output-dir", str(output),
        "--validation-fraction", "0.25", "--seed", "13",
    ])
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["records"] == 4
    assert manifest["outputs"]["train.jsonl"]["records"] == 3
    assert manifest["outputs"]["validation.jsonl"]["records"] == 1
    assert len((output / "train.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_cli_trains_and_evaluates_assistant_only_conversation_objective(tmp_path):
    source = tmp_path / "conversations.jsonl"
    _write_dataset(source)
    checkpoint = tmp_path / "conversation.training.json"
    run_dir = tmp_path / "conversation-run"
    cli.main([
        "train", "--text", str(source), "--data-format", "conversations",
        "--checkpoint", str(checkpoint), "--run-dir", str(run_dir),
        "--steps", "1", "--batch-size", "1", "--context-length", "4",
        "--model-dim", "8", "--heads", "2", "--layers", "1",
        "--validation-fraction", "0.25", "--evaluation-batches", "1",
        "--checkpoint-every", "1", "--seed", "29",
    ])
    report = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert report["summary"]["global_step"] == 1
    assert report["summary"]["validation_loss"] >= 0
    assert report["details"]["data_format"] == "conversations"
    assert report["details"]["training_bytes"] > 4
    assert report["details"]["corpus_stats"]["training"]["records"] == 4
    metadata = json.loads(checkpoint.read_text(encoding="utf-8"))["run_metadata"]
    assert metadata["data_format"] == "conversations"
    assert metadata["corpus_stats"]["training"]["records"] == 4

    evaluation = tmp_path / "conversation-eval.json"
    cli.main([
        "evaluate", "--checkpoint", str(tmp_path / "conversation.training.inference.json"),
        "--text", str(source), "--data-format", "conversations",
        "--output", str(evaluation), "--batch-size", "1", "--batches", "1",
    ])
    result = json.loads(evaluation.read_text(encoding="utf-8"))
    assert result["held_out"]["objective"] == "assistant-token-only"


def test_fixed_reference_benchmark_saves_metrics_and_review_criteria(tmp_path):
    from rid_gpt.config import GPTConfig
    from rid_gpt.model import GPTLanguageModel
    from rid_gpt.checkpoint import save_checkpoint

    model = GPTLanguageModel(GPTConfig(
        context_length=8, model_dim=8, heads=2, layers=1,
        feedforward_dim=16, memory_limit_bytes=64 * 1024 * 1024, seed=31,
    ))
    checkpoint = tmp_path / "benchmark-model.json"
    save_checkpoint(model, checkpoint)
    cases = tmp_path / "benchmark.jsonl"
    cases.write_text(
        json.dumps({
            "id": "definition-1", "category": "definitions",
            "prompt": "Define RID.", "reference": "RID is an AI framework.",
            "required_terms": ["AI", "framework"],
            "criteria": "Check that the answer identifies RID as a model-development framework.",
        }) + "\n",
        encoding="utf-8",
    )
    report_path = tmp_path / "benchmark-report.json"
    cli.main([
        "evaluate", "--checkpoint", str(checkpoint),
        "--benchmark", str(cases), "--output", str(report_path),
        "--max-new-tokens", "3",
    ])
    report = json.loads(report_path.read_text(encoding="utf-8"))["reference_benchmark"]
    assert report["case_count"] == 1
    assert report["samples"][0]["criteria"].startswith("Check that")
    assert "mean_token_f1" in report
    assert "limitations" in report


def test_instruction_tuning_resume_is_bitwise_reproducible(tmp_path):
    from rid_v3.optim import Adam
    from rid_gpt.checkpoint import load_training_checkpoint, save_training_checkpoint
    from rid_gpt.config import GPTConfig
    from rid_gpt.model import GPTLanguageModel
    from rid_gpt.training import train

    records = [
        {"messages": [
            {"role": "user", "content": "What is the first concept?"},
            {"role": "assistant", "content": "The first answer explains a framework."},
        ]},
        {"messages": [
            {"role": "user", "content": "What is the second concept?"},
            {"role": "assistant", "content": "The second answer explains reproducibility."},
        ]},
    ]
    text, mask = encode_conversations(records)

    def model():
        return GPTLanguageModel(GPTConfig(
            context_length=8, model_dim=8, heads=2, layers=1,
            feedforward_dim=16, memory_limit_bytes=64 * 1024 * 1024, seed=37,
        ))

    def weights(value):
        return [parameter.tensor.to_flat_list() for parameter in value.parameters()]

    full = model()
    full_optimizer = Adam(full.parameters(), 0.001)
    train(full, text, steps=4, batch_size=1, seed=41, optimizer=full_optimizer, target_mask=mask)

    partial = model()
    partial_optimizer = Adam(partial.parameters(), 0.001)
    train(partial, text, steps=2, batch_size=1, seed=41, optimizer=partial_optimizer, target_mask=mask)
    checkpoint = tmp_path / "instruction-resume.json"
    save_training_checkpoint(
        partial, partial_optimizer, checkpoint, global_step=2,
        run_metadata={"objective": "assistant-only"},
    )
    restored, optimizer, step, metadata = load_training_checkpoint(checkpoint)
    assert metadata == {"objective": "assistant-only"}
    train(
        restored, text, steps=2, batch_size=1, seed=41,
        optimizer=optimizer, start_step=step, target_mask=mask,
    )
    assert weights(restored) == weights(full)
    assert optimizer.step_count == full_optimizer.step_count == 4


def test_prepared_train_and_validation_files_can_be_used_directly(tmp_path):
    source = tmp_path / "source.jsonl"
    _write_dataset(source)
    prepared = tmp_path / "prepared"
    cli.main([
        "prepare-corpus", "--input", str(source), "--output-dir", str(prepared),
        "--validation-fraction", "0.25", "--seed", "43",
    ])
    checkpoint = tmp_path / "prepared.training.json"
    run_dir = tmp_path / "prepared-run"
    cli.main([
        "train", "--text", str(prepared / "train.jsonl"),
        "--validation-text", str(prepared / "validation.jsonl"),
        "--data-format", "conversations",
        "--checkpoint", str(checkpoint), "--run-dir", str(run_dir),
        "--steps", "1", "--batch-size", "1", "--context-length", "4",
        "--model-dim", "8", "--heads", "2", "--layers", "1",
        "--checkpoint-every", "1", "--seed", "43",
    ])
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert manifest["details"]["data_format"] == "conversations"
    assert manifest["details"]["corpus_stats"]["validation"]["records"] == 1
