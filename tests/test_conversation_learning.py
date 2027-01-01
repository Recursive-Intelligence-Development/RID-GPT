import json

from rid_gpt.conversation_cli import train_conversations_main
from rid_gpt.corpus import (
    encode_conversations,
    load_conversation_jsonl,
    render_conversations,
    split_conversations,
)
from rid_gpt.tokenizer import BPETokenizer
from rid_gpt.training import sample_batch_masked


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


def test_bpe_conversation_encoding_keeps_assistant_mask_token_aligned(tmp_path):
    path = tmp_path / "conversations.jsonl"
    records = sample_records("RID", 4)
    write_records(path, records)
    loaded, stats = load_conversation_jsonl(path)
    training, validation = split_conversations(loaded, 0.25, seed=13)
    tokenizer = BPETokenizer.train(render_conversations(training), vocab_size=320)

    token_ids, target_mask = encode_conversations(training, tokenizer)
    validation_ids, validation_mask = encode_conversations(validation, tokenizer)

    assert len(token_ids) == len(target_mask)
    assert len(validation_ids) == len(validation_mask)
    rendered = render_conversations(training)
    assert token_ids == tokenizer.encode(rendered)
    assert tokenizer.decode(token_ids) == rendered
    assert 0 < sum(target_mask) < len(token_ids)
    assert any(target_mask)
    assert any(validation_mask)
    assert stats["records"] == 4


def test_masked_batch_contains_only_assistant_supervision():
    records = sample_records("RID", 3)
    tokenizer = BPETokenizer.train(render_conversations(records), vocab_size=300)
    token_ids, target_mask = encode_conversations(records, tokenizer)
    _, _, batch_mask = sample_batch_masked(
        token_ids, target_mask, batch_size=2, context_length=8, seed=23,
    )
    assert len(batch_mask) == 16
    assert any(batch_mask)
    assert all(type(value) is bool for value in batch_mask)


def test_conversation_training_saves_and_resumes_bpe_checkpoint(tmp_path):
    training = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    write_records(training, sample_records("training", 4))
    write_records(validation, sample_records("heldout", 2))
    checkpoint = tmp_path / "conversation-model.json"

    args = [
        "--train", str(training),
        "--validation", str(validation),
        "--checkpoint", str(checkpoint),
        "--steps", "1",
        "--batch-size", "1",
        "--context-length", "8",
        "--model-dim", "8",
        "--heads", "2",
        "--layers", "1",
        "--evaluation-batches", "1",
        "--tokenizer", "bpe",
        "--vocab-size", "300",
        "--seed", "29",
    ]
    train_conversations_main(args)
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert payload["format"] == "rid-gpt-checkpoint-v3"
    assert payload["training_state"]["data_format"] == "conversation-jsonl-assistant-only-v1"
    assert payload["training_state"]["tokenizer_algorithm"] == "rid-gpt-byte-fallback-bpe-v1"

    train_conversations_main(args + ["--resume"])
    resumed = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert resumed["training_state"]["steps_completed"] == 2
    report = json.loads(
        checkpoint.with_suffix(checkpoint.suffix + ".conversation-training.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["objective"] == "assistant-token-only"
    assert report["training_supervised_tokens"] > 0
    assert report["validation_supervised_tokens"] > 0


def test_conversation_loader_rejects_missing_assistant_response(tmp_path):
    path = tmp_path / "invalid.jsonl"
    write_records(path, [{"messages": [{"role": "user", "content": "Hello"}]}])
    try:
        load_conversation_jsonl(path, require_multiple=False)
    except ValueError as exc:
        assert "assistant response" in str(exc)
    else:
        raise AssertionError("conversation without an assistant response was accepted")



def test_tokenizer_offsets_cover_the_original_utf8_stream():
    text = "User: Hello, കേരളം!\nAssistant: RID learns. 🧠"
    tokenizer = BPETokenizer.train(text * 10, vocab_size=320)
    token_ids, offsets = tokenizer.encode_with_offsets(text)
    raw = text.encode("utf-8")
    assert token_ids == tokenizer.encode(text)
    assert len(token_ids) == len(offsets)
    assert tokenizer.decode(token_ids) == text
    assert offsets[0][0] == 0
    assert offsets[-1][1] == len(raw)
    assert all(left[1] == right[0] for left, right in zip(offsets, offsets[1:]))
    assert all(raw[start:end] for start, end in offsets)
