"""Train RID-GPT on curated conversations with assistant-only supervision."""

import argparse
import hashlib
import json
from pathlib import Path

from .checkpoint import load_checkpoint, load_training_checkpoint, save_checkpoint
from .config import GPTConfig
from .corpus import encode_conversations, load_conversation_jsonl, render_conversations
from .evaluation import evaluate, perplexity
from .model import GPTLanguageModel
from .tokenizer import BPETokenizer, ByteTokenizer
from .training import train


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _tokenizer_sample(records, max_bytes):
    """Select a deterministic, evenly spaced subset of training conversations."""
    if type(max_bytes) is not int or max_bytes < 1024:
        raise ValueError("tokenizer sample size must be at least 1024 bytes")
    chunks = [render_conversations([record]) for record in records]
    sizes = [len(chunk.encode("utf-8")) for chunk in chunks]
    total = sum(sizes)
    if total <= max_bytes:
        return "\n".join(chunks)
    average = max(1, total // max(1, len(chunks)))
    sample_count = min(len(chunks), max(1, max_bytes // average))
    stride = len(chunks) / sample_count
    selected = []
    used = 0
    for position in range(sample_count):
        chunk = chunks[min(len(chunks) - 1, int(position * stride))]
        size = len(chunk.encode("utf-8"))
        if used + size <= max_bytes:
            selected.append(chunk)
            used += size
    if not selected:
        raise ValueError("could not select a non-empty tokenizer training sample")
    return "\n".join(selected)


def _select_evenly(records, limit):
    if type(limit) is not int or limit <= 0:
        raise ValueError("conversation limit must be a positive integer")
    if len(records) <= limit:
        return records
    stride = len(records) / limit
    return [records[min(len(records) - 1, int(index * stride))] for index in range(limit)]


def _records_bytes(records):
    return "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        for record in records
    ).encode("utf-8")


def train_conversations_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train RID-GPT on role-tagged conversations with assistant-only loss"
    )
    parser.add_argument("--train", required=True, help="Training conversation JSONL")
    parser.add_argument("--validation", required=True, help="Held-out validation conversation JSONL")
    parser.add_argument("--checkpoint", default="checkpoints/rid-gpt-conversations.json")
    parser.add_argument("--steps", type=int, default=100, help="Additional optimizer steps")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--model-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--evaluation-batches", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--init-checkpoint", help="Optional pretrained checkpoint to fine-tune")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--tokenizer", choices=("byte", "bpe"), default="bpe")
    parser.add_argument("--vocab-size", type=int, default=320)
    parser.add_argument("--tokenizer-sample-bytes", type=int, default=100_000)
    parser.add_argument("--max-train-conversations", type=int, default=3000)
    parser.add_argument("--max-validation-conversations", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    if args.steps <= 0 or args.batch_size <= 0 or args.evaluation_batches <= 0 or args.log_every <= 0:
        parser.error("--steps, --batch-size, --evaluation-batches and --log-every must be positive")
    if args.init_checkpoint and Path(args.init_checkpoint).resolve() == Path(args.checkpoint).resolve():
        parser.error("--init-checkpoint and --checkpoint must be different files")

    train_path, validation_path = Path(args.train), Path(args.validation)
    train_bytes, validation_bytes = train_path.read_bytes(), validation_path.read_bytes()
    if train_bytes == validation_bytes:
        parser.error("training and validation files must not contain identical bytes")
    train_records, train_stats = load_conversation_jsonl(train_path, require_multiple=False)
    validation_records, validation_stats = load_conversation_jsonl(
        validation_path, require_multiple=False,
    )
    train_keys = {
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for record in train_records
    }
    validation_keys = {
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for record in validation_records
    }
    if train_keys & validation_keys:
        parser.error("training and validation conversations overlap")
    train_records = _select_evenly(train_records, args.max_train_conversations)
    validation_records = _select_evenly(validation_records, args.max_validation_conversations)
    selected_train_bytes = _records_bytes(train_records)
    selected_validation_bytes = _records_bytes(validation_records)

    base_model = None
    base_checkpoint_sha256 = None
    if args.init_checkpoint:
        base_path = Path(args.init_checkpoint)
        base_bytes = base_path.read_bytes()
        base_payload = json.loads(base_bytes.decode("utf-8"))
        base_model = load_checkpoint(base_path)
        tokenizer = base_model.tokenizer
        config = base_model.config
        expected_dimensions = {
            "context_length": args.context_length,
            "model_dim": args.model_dim,
            "heads": args.heads,
            "layers": args.layers,
            "feedforward_dim": args.model_dim * 2,
            "seed": args.seed,
        }
        for key, value in expected_dimensions.items():
            if config.to_dict().get(key) != value:
                parser.error(f"initial checkpoint {key} differs from requested fine-tuning configuration")
        if args.tokenizer == "bpe" and not isinstance(tokenizer, BPETokenizer):
            parser.error("initial checkpoint does not contain a BPE tokenizer")
        if args.tokenizer == "byte" and not isinstance(tokenizer, ByteTokenizer):
            parser.error("initial checkpoint does not contain a byte tokenizer")
        base_state = base_payload.get("training_state") or {}
        tokenizer_sample_bytes = base_state.get("tokenizer_sample_bytes")
        tokenizer_sample_sha256 = base_state.get("tokenizer_sample_sha256")
        if type(tokenizer_sample_bytes) is not int or not isinstance(tokenizer_sample_sha256, str):
            parser.error("initial checkpoint is missing tokenizer-fit provenance")
        base_checkpoint_sha256 = _sha256(base_bytes)
    else:
        tokenizer_text = _tokenizer_sample(train_records, args.tokenizer_sample_bytes)
        tokenizer = (
            BPETokenizer.train(tokenizer_text, vocab_size=args.vocab_size)
            if args.tokenizer == "bpe" else ByteTokenizer()
        )
        tokenizer_sample_bytes = len(tokenizer_text.encode("utf-8"))
        tokenizer_sample_sha256 = _sha256(tokenizer_text.encode("utf-8"))
        config = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            context_length=args.context_length,
            model_dim=args.model_dim,
            heads=args.heads,
            layers=args.layers,
            feedforward_dim=args.model_dim * 2,
            seed=args.seed,
        )
    training_ids, training_mask = encode_conversations(train_records, tokenizer)
    validation_ids, validation_mask = encode_conversations(validation_records, tokenizer)
    if len(training_ids) <= config.context_length or len(validation_ids) <= config.context_length:
        parser.error("training and validation token sequences must exceed --context-length")

    train_hash = _sha256(selected_train_bytes)
    validation_hash = _sha256(selected_validation_bytes)
    combined_hash = _sha256(selected_train_bytes + b"\0" + selected_validation_bytes)
    expected_state = {
        "data_format": "conversation-jsonl-assistant-only-v1",
        "training_sha256": train_hash,
        "validation_sha256": validation_hash,
        "corpus_sha256": combined_hash,
        "training_source_sha256": _sha256(train_bytes),
        "validation_source_sha256": _sha256(validation_bytes),
        "max_train_conversations": args.max_train_conversations,
        "max_validation_conversations": args.max_validation_conversations,
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "log_every": args.log_every,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "tokenizer_fingerprint": tokenizer.fingerprint,
        "tokenizer_algorithm": tokenizer.algorithm,
        "tokenizer_sample_bytes": tokenizer_sample_bytes,
        "tokenizer_sample_sha256": tokenizer_sample_sha256,
    }

    optimizer = None
    start_step = 0
    if args.resume:
        try:
            model, optimizer, previous_state = load_training_checkpoint(args.checkpoint)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"cannot resume checkpoint: {exc}")
        if model.config.to_dict() != config.to_dict():
            parser.error("resume model configuration differs from checkpoint")
        if model.tokenizer.fingerprint != tokenizer.fingerprint:
            parser.error("resume tokenizer differs from the training split")
        for key, value in expected_state.items():
            if previous_state.get(key) != value:
                parser.error(f"resume {key} differs from checkpoint")
        if optimizer.learning_rate != args.learning_rate:
            parser.error("resume learning rate differs from checkpoint")
        start_step = optimizer.step_count
    elif base_model is not None:
        model = base_model
    else:
        model = GPTLanguageModel(config, tokenizer=tokenizer)

    history, optimizer = train(
        model,
        token_ids=training_ids,
        target_mask=training_mask,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        log_every=args.log_every,
        validation_token_ids=validation_ids,
        validation_target_mask=validation_mask,
        evaluation_batches=args.evaluation_batches,
        optimizer=optimizer,
        start_step=start_step,
    )
    validation_loss = evaluate(
        model,
        token_ids=validation_ids,
        target_mask=validation_mask,
        batch_size=args.batch_size,
        batches=args.evaluation_batches,
        seed=args.seed + 10_000,
    )
    total_steps = optimizer.step_count
    state = {
        **expected_state,
        "steps_completed": total_steps,
        "learning_rate": args.learning_rate,
        "training_records": len(train_records),
        "validation_records": len(validation_records),
        "training_source": str(train_path),
        "validation_source": str(validation_path),
    }
    save_checkpoint(model, args.checkpoint, optimizer=optimizer, training_state=state)
    report = {
        "format": "rid-gpt-conversation-experiment-v1",
        **state,
        "config": config.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "tokenizer_sample_bytes": tokenizer_sample_bytes,
        "tokenizer_sample_sha256": tokenizer_sample_sha256,
        "training_tokens": len(training_ids),
        "validation_tokens": len(validation_ids),
        "training_supervised_tokens": sum(training_mask),
        "validation_supervised_tokens": sum(validation_mask),
        "training_source_stats": train_stats,
        "validation_source_stats": validation_stats,
        "steps_this_run": args.steps,
        "final_training_loss": history[-1],
        "validation_loss": validation_loss,
        "validation_perplexity": perplexity(validation_loss),
        "objective": "assistant-token-only",
        "checkpoint": str(args.checkpoint),
        "resume": args.resume,
        "quality_note": "Loss/perplexity do not establish conversational quality; inspect fixed-prompt samples and complete independent human review.",
    }
    report_path = Path(args.checkpoint).with_suffix(
        Path(args.checkpoint).suffix + ".conversation-training.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"conversation experiment steps_completed={total_steps}")
    print(f"saved checkpoint: {args.checkpoint}")
    print(f"saved report: {report_path}")
    print(f"assistant-only held-out loss={validation_loss:.6f} perplexity={perplexity(validation_loss):.4f}")
