import json

from rid_gpt.checkpoint import load_checkpoint, save_checkpoint
from rid_gpt.config import GPTConfig
from rid_gpt.model import GPTLanguageModel
from rid_gpt.tokenizer import BPETokenizer, ByteTokenizer


def test_bpe_training_and_unicode_round_trip_are_deterministic():
    text = ("RID learns language. കേരളം 🧠 and ideas connect. " * 30)
    first = BPETokenizer.train(text, vocab_size=320)
    second = BPETokenizer.train(text, vocab_size=320)

    assert first.to_dict() == second.to_dict()
    assert first.fingerprint == second.fingerprint
    assert first.decode(first.encode(text)) == text
    assert first.vocab_size >= 256


def test_byte_tokenizer_remains_compatible():
    tokenizer = ByteTokenizer()
    text = "RID learns. കേരളം 🧠"
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert tokenizer.vocab_size == 256


def test_model_requires_matching_tokenizer_vocabulary():
    tokenizer = BPETokenizer.train("hello hello world " * 20, vocab_size=280)
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=8,
        model_dim=8,
        heads=2,
        layers=1,
        feedforward_dim=16,
    )
    model = GPTLanguageModel(config, tokenizer=tokenizer)
    assert model.tokenizer.fingerprint == tokenizer.fingerprint


def test_bpe_checkpoint_round_trip_preserves_tokenizer(tmp_path):
    tokenizer = BPETokenizer.train("hello hello world " * 20, vocab_size=280)
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=8,
        model_dim=8,
        heads=2,
        layers=1,
        feedforward_dim=16,
    )
    model = GPTLanguageModel(config, tokenizer=tokenizer)
    checkpoint = tmp_path / "bpe-checkpoint.json"
    save_checkpoint(model, checkpoint)

    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert payload["format"] == "rid-gpt-checkpoint-v3"
    restored = load_checkpoint(checkpoint)
    assert restored.config == model.config
    assert restored.tokenizer.fingerprint == tokenizer.fingerprint


def test_legacy_byte_checkpoint_format_still_loads(tmp_path):
    config = GPTConfig(
        context_length=8,
        model_dim=8,
        heads=2,
        layers=1,
        feedforward_dim=16,
    )
    model = GPTLanguageModel(config)
    checkpoint = tmp_path / "legacy-byte-checkpoint.json"
    save_checkpoint(model, checkpoint)
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    payload["format"] = "rid-gpt-checkpoint-v2"
    payload.pop("tokenizer")
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")

    restored = load_checkpoint(checkpoint)
    assert isinstance(restored.tokenizer, ByteTokenizer)
    assert restored.config.vocab_size == 256



def test_training_and_resume_use_the_embedded_bpe_tokenizer(tmp_path):
    from rid_gpt.checkpoint import load_training_checkpoint
    from rid_gpt.training import train

    text = "hello hello world. RID learns words and ideas. " * 20
    tokenizer = BPETokenizer.train(text, vocab_size=280)
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=8,
        model_dim=8,
        heads=2,
        layers=1,
        feedforward_dim=16,
        seed=23,
    )
    model = GPTLanguageModel(config, tokenizer=tokenizer)
    history, optimizer = train(
        model, text, steps=1, batch_size=1, learning_rate=0.001, seed=23,
    )
    assert len(history) == 1
    checkpoint = tmp_path / "bpe-resume.json"
    save_checkpoint(
        model,
        checkpoint,
        optimizer=optimizer,
        training_state={"tokenizer_fingerprint": tokenizer.fingerprint},
    )
    restored, restored_optimizer, state = load_training_checkpoint(checkpoint)
    assert restored.tokenizer.fingerprint == tokenizer.fingerprint
    assert restored_optimizer.step_count == 1
    assert state["tokenizer_fingerprint"] == tokenizer.fingerprint
