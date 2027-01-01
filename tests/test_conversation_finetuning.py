import json

from rid_gpt.conversation_cli import train_conversations_main
from rid_gpt.corpus import load_conversation_jsonl, render_conversations


def write_records(path, records):
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def sample_records(prefix, count):
    return [
        {
            "messages": [
                {"role": "user", "content": f"{prefix} question {index}?"},
                {"role": "assistant", "content": f"{prefix} answer {index} explains the idea clearly."},
            ]
        }
        for index in range(count)
    ]





def test_conversation_finetuning_starts_from_and_tracks_pretrained_checkpoint(tmp_path):
    import hashlib

    from rid_gpt.checkpoint import save_checkpoint
    from rid_gpt.config import GPTConfig
    from rid_gpt.model import GPTLanguageModel
    from rid_gpt.tokenizer import BPETokenizer
    from rid_v3.optim import Adam

    training = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    write_records(training, sample_records("training", 4))
    write_records(validation, sample_records("heldout", 2))

    train_records, _ = load_conversation_jsonl(training, require_multiple=False)
    tokenizer_text = render_conversations(train_records)
    tokenizer = BPETokenizer.train(tokenizer_text, vocab_size=300)
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=8,
        model_dim=8,
        heads=2,
        layers=1,
        feedforward_dim=16,
        seed=31,
    )
    base_model = GPTLanguageModel(config, tokenizer=tokenizer)
    base_optimizer = Adam(base_model.parameters(), learning_rate=0.001)
    base_checkpoint = tmp_path / "base-language-model.json"
    sample_bytes = tokenizer_text.encode("utf-8")
    save_checkpoint(
        base_model,
        base_checkpoint,
        optimizer=base_optimizer,
        training_state={
            "tokenizer_sample_bytes": len(sample_bytes),
            "tokenizer_sample_sha256": hashlib.sha256(sample_bytes).hexdigest(),
        },
    )

    checkpoint = tmp_path / "fine-tuned-model.json"
    args = [
        "--train", str(training),
        "--validation", str(validation),
        "--checkpoint", str(checkpoint),
        "--init-checkpoint", str(base_checkpoint),
        "--steps", "1",
        "--batch-size", "1",
        "--context-length", "8",
        "--model-dim", "8",
        "--heads", "2",
        "--layers", "1",
        "--evaluation-batches", "1",
        "--log-every", "1",
        "--tokenizer", "bpe",
        "--seed", "31",
    ]
    train_conversations_main(args)
    first = json.loads(checkpoint.read_text(encoding="utf-8"))
    base_sha = hashlib.sha256(base_checkpoint.read_bytes()).hexdigest()
    assert first["training_state"]["base_checkpoint_sha256"] == base_sha
    assert first["training_state"]["steps_completed"] == 1

    train_conversations_main(args + ["--resume"])
    resumed = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert resumed["training_state"]["base_checkpoint_sha256"] == base_sha
    assert resumed["training_state"]["steps_completed"] == 2
