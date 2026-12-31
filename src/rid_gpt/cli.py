"""Unified and focused command-line entry points for RID-GPT."""

import argparse
import hashlib
import json
from pathlib import Path

from .checkpoint import (
    load_checkpoint, load_training_checkpoint, save_checkpoint, save_training_checkpoint,
)
from .config import GPTConfig
from .data import split_text
from .corpus import encode_conversations, load_conversation_jsonl, split_conversations
from .evaluation import evaluate, perplexity
from .generation import generate
from .generation_evaluation import evaluate_prompts, evaluate_reference_benchmark
from .model import GPTLanguageModel
from .runs import TrainingRun
from .tokenizer import ByteTokenizer
from .training import train


def prepare_corpus_main(argv=None):
    parser = argparse.ArgumentParser(description="Validate and split a conversational JSONL corpus")
    parser.add_argument("--input", required=True, help="UTF-8 JSONL conversation dataset")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    records, stats = load_conversation_jsonl(args.input)
    train_records, validation_records = split_conversations(
        records, args.validation_fraction, args.seed,
    )
    destination = Path(args.output_dir)
    if (destination / "manifest.json").exists() or (destination / "train.jsonl").exists() or (destination / "validation.jsonl").exists():
        parser.error("output directory already contains a prepared corpus")
    destination.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, subset in (("train.jsonl", train_records), ("validation.jsonl", validation_records)):
        path = destination / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in subset),
            encoding="utf-8",
        )
        temporary.replace(path)
        outputs[name] = {"records": len(subset), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = {
        "format": "rid-gpt-corpus-manifest-v1", "source": str(args.input),
        **stats, "seed": args.seed, "validation_fraction": args.validation_fraction,
        "outputs": outputs,
    }
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"prepared {len(records)} unique conversations in {destination}")


def train_main(argv=None):
    parser = argparse.ArgumentParser(description="Train or resume a RID-GPT model")
    parser.add_argument("--text", required=True, help="UTF-8 text corpus or conversation JSONL")
    parser.add_argument("--data-format", choices=("text", "conversations"), default="text")
    parser.add_argument("--validation-text", help="Optional separate held-out text or conversation JSONL file")
    parser.add_argument("--checkpoint", default="checkpoints/rid-gpt.training.json")
    parser.add_argument("--run-dir", help="Run directory; defaults to runs/<corpus-hash-prefix>-seed<seed>")
    parser.add_argument("--resume", action="store_true", help="Resume model, Adam moments and global step")
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--steps", type=int, default=100, help="Additional steps to execute")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=32)
    parser.add_argument("--model-dim", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--evaluation-batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    if args.checkpoint_every <= 0:
        parser.error("--checkpoint-every must be positive")
    if args.steps <= 0 or args.batch_size <= 0 or args.evaluation_batches <= 0:
        parser.error("--steps, --batch-size and --evaluation-batches must be positive")

    corpus_path = Path(args.text)
    corpus_bytes = corpus_path.read_bytes()
    validation_source_bytes = Path(args.validation_text).read_bytes() if args.validation_text else b""
    if args.validation_text and validation_source_bytes == corpus_bytes:
        parser.error("training and validation files must not contain identical bytes")
    identity_bytes = (
        corpus_bytes + b"\0" + validation_source_bytes
        if args.validation_text else corpus_bytes
    )
    tokenizer = ByteTokenizer()
    training_mask = validation_mask = None
    corpus_stats = {}
    if args.data_format == "text":
        corpus_text = corpus_bytes.decode("utf-8")
        if args.validation_text:
            training_text = corpus_text
            validation_text = validation_source_bytes.decode("utf-8")
        else:
            training_text, validation_text = split_text(corpus_text, args.validation_fraction)
    else:
        records, training_stats = load_conversation_jsonl(
            corpus_path, require_multiple=not bool(args.validation_text),
        )
        if args.validation_text:
            validation_records, validation_stats = load_conversation_jsonl(
                args.validation_text, require_multiple=False,
            )
            train_keys = {
                json.dumps(record, ensure_ascii=False, sort_keys=True)
                for record in records
            }
            validation_keys = {
                json.dumps(record, ensure_ascii=False, sort_keys=True)
                for record in validation_records
            }
            if train_keys & validation_keys:
                parser.error("training and validation conversation files overlap")
            train_records = records
        else:
            train_records, validation_records = split_conversations(
                records, args.validation_fraction, args.seed,
            )
            validation_stats = {}
        training_text, training_mask = encode_conversations(train_records)
        validation_text, validation_mask = encode_conversations(validation_records)
        corpus_stats = {"training": training_stats, "validation": validation_stats}
    config = GPTConfig(
        context_length=args.context_length, model_dim=args.model_dim,
        heads=args.heads, layers=args.layers, feedforward_dim=args.model_dim * 2, seed=args.seed,
    )
    if len(tokenizer.encode(training_text)) <= config.context_length:
        parser.error("training portion must contain more bytes than --context-length")
    if len(tokenizer.encode(validation_text)) <= config.context_length:
        parser.error("validation portion must contain more bytes than --context-length")
    hyperparameters = {
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "validation_fraction": None if args.validation_text else args.validation_fraction,
        "evaluation_batches": args.evaluation_batches, "data_format": args.data_format,
    }
    run_dir = args.run_dir or f"runs/{hashlib.sha256(identity_bytes).hexdigest()[:12]}-seed{args.seed}"
    if args.resume:
        model, optimizer, start_step, saved_metadata = load_training_checkpoint(args.checkpoint)
        if model.config.to_dict() != config.to_dict():
            parser.error("resume model configuration differs from checkpoint")
        if (
            saved_metadata.get("hyperparameters") != hyperparameters
            or saved_metadata.get("seed") != args.seed
            or saved_metadata.get("corpus_sha256") != hashlib.sha256(identity_bytes).hexdigest()
            or saved_metadata.get("training_bytes") != len(tokenizer.encode(training_text))
            or saved_metadata.get("validation_bytes") != len(tokenizer.encode(validation_text))
        ):
            parser.error("resume corpus identity, split, hyperparameters or seed differ from checkpoint")
    else:
        model = GPTLanguageModel(config)
        from rid_v3.optim import Adam
        optimizer = Adam(model.parameters(), learning_rate=args.learning_rate)
        start_step = 0
    metadata = {
        "corpus_sha256": hashlib.sha256(identity_bytes).hexdigest(),
        "training_bytes": len(tokenizer.encode(training_text)),
        "validation_bytes": len(tokenizer.encode(validation_text)),
        "config": config.to_dict(),
        "hyperparameters": hyperparameters,
        "seed": args.seed, "data_format": args.data_format, "corpus_stats": corpus_stats,
    }
    run = TrainingRun(
        run_dir, corpus_bytes=identity_bytes, config=config.to_dict(),
        hyperparameters=hyperparameters, seed=args.seed, resume=args.resume,
        details={
            "data_format": args.data_format,
            "training_bytes": len(tokenizer.encode(training_text)),
            "validation_bytes": len(tokenizer.encode(validation_text)),
            "corpus_stats": corpus_stats,
            "validation_source_sha256": hashlib.sha256(validation_source_bytes).hexdigest() if args.validation_text else None,
        },
    )
    if args.resume:
        run.reconcile_metrics(start_step)
    else:
        # Establish a durable step-zero recovery point before the first update.
        save_training_checkpoint(
            model, optimizer, args.checkpoint,
            global_step=0, run_metadata=metadata,
        )

    def metrics_callback(step, **metrics):
        run.log(
            step, checkpoint_written=(step % args.checkpoint_every == 0 or step == start_step + args.steps),
            **metrics,
        )

    def checkpoint_callback(current_model, current_optimizer, step):
        if step % args.checkpoint_every == 0 or step == start_step + args.steps:
            save_training_checkpoint(
                current_model, current_optimizer, args.checkpoint,
                global_step=step, run_metadata=metadata,
            )

    history = train(
        model, training_text, steps=args.steps, batch_size=args.batch_size,
        learning_rate=args.learning_rate, seed=args.seed,
        validation_text=validation_text, evaluation_batches=args.evaluation_batches,
        optimizer=optimizer, start_step=start_step, checkpoint_callback=checkpoint_callback,
        target_mask=training_mask, validation_target_mask=validation_mask,
        metrics_callback=metrics_callback,
    )
    validation_loss = evaluate(
        model, validation_text, batch_size=args.batch_size,
        batches=args.evaluation_batches, seed=args.seed + 10_000,
        target_mask=validation_mask,
    )
    save_training_checkpoint(
        model, optimizer, args.checkpoint,
        global_step=optimizer.step_count, run_metadata=metadata,
    )
    save_checkpoint(model, Path(args.checkpoint).with_suffix(".inference.json"))
    run.finish(
        global_step=optimizer.step_count,
        final_training_loss=history[-1],
        validation_loss=validation_loss,
        validation_perplexity=perplexity(validation_loss),
        resumable_checkpoint=str(args.checkpoint),
    )
    print(f"saved resumable checkpoint: {args.checkpoint}")
    print(f"run directory: {run_dir}")
    print(f"held-out loss={validation_loss:.6f} perplexity={perplexity(validation_loss):.4f}")


def generate_main(argv=None):
    parser = argparse.ArgumentParser(description="Generate text from RID-GPT")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args(argv)
    model = load_checkpoint(args.checkpoint)
    tokenizer = ByteTokenizer()
    output = generate(model, tokenizer.encode(args.prompt), args.tokens)
    print(tokenizer.decode(output))


def evaluate_main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a RID-GPT checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", help="Held-out UTF-8 text corpus or conversation JSONL")
    parser.add_argument("--data-format", choices=("text", "conversations"), default="text")
    parser.add_argument("--prompts", help="UTF-8 file containing one generation prompt per line")
    parser.add_argument("--benchmark", help="JSONL fixed-prompt/reference benchmark cases")
    parser.add_argument("--output", default="evaluation-report.json")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args(argv)
    if not args.text and not args.prompts and not args.benchmark:
        parser.error("provide --text, --prompts and/or --benchmark")
    model = load_checkpoint(args.checkpoint)
    report = {"format": "rid-gpt-evaluation-suite-v1", "checkpoint": args.checkpoint}
    if args.text:
        held_out_mask = None
        if args.data_format == "text":
            held_out_text = Path(args.text).read_text(encoding="utf-8")
        else:
            held_records, held_stats = load_conversation_jsonl(args.text)
            held_out_text, held_out_mask = encode_conversations(held_records)
            report["held_out_dataset"] = held_stats
        loss = evaluate(
            model, held_out_text, batch_size=args.batch_size, batches=args.batches,
            seed=args.seed, target_mask=held_out_mask,
        )
        report["held_out"] = {
            "loss": loss, "perplexity": perplexity(loss),
            "objective": "assistant-token-only" if held_out_mask is not None else "all-next-tokens",
        }
        print(f"held-out loss: {loss:.6f}; perplexity: {perplexity(loss):.4f}")
    if args.prompts:
        prompts = [line.strip() for line in Path(args.prompts).read_text(encoding="utf-8").splitlines() if line.strip()]
        generation_report = evaluate_prompts(
            model, prompts, max_new_tokens=args.max_new_tokens,
        )
        report["generation"] = generation_report
        for sample in generation_report["samples"]:
            print(f"\nPrompt: {sample['prompt']}\nCompletion: {sample['completion']}")
    if args.benchmark:
        benchmark_cases = [
            json.loads(line)
            for line in Path(args.benchmark).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        benchmark_report = evaluate_reference_benchmark(
            model, benchmark_cases, max_new_tokens=args.max_new_tokens,
        )
        report["reference_benchmark"] = benchmark_report
        print(
            f"reference benchmark: token_f1={benchmark_report['mean_token_f1']:.4f}; "
            f"exact_match={benchmark_report['normalized_exact_match_rate']:.4f}"
        )
        for sample in benchmark_report["samples"]:
            print(f"\nBenchmark {sample['id']} ({sample['category']})")
            print(f"Prompt: {sample['prompt']}")
            print(f"Reference: {sample['reference']}")
            print(f"Completion: {sample['completion']}")
            if sample["criteria"]:
                print(f"Human review criteria: {sample['criteria']}")
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved evaluation report: {destination}")


def chat_main(argv=None):
    """Run an interactive internet-backed RID-GPT chat session."""
    import os
    from .terminal_ui import TerminalUI
    from .chat import RIDChatbot
    from .web_search import TavilySearchProvider, WebSearchConfigurationError, WebSearchError
    parser = argparse.ArgumentParser(description="Chat with RID-GPT using current web search results")
    parser.add_argument("--checkpoint", help="Optional trained RID-GPT checkpoint for model-generated answers")
    parser.add_argument("--max-results", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args(argv)

    checkpoint = args.checkpoint
    if checkpoint is None:
        for candidate in (
            Path("checkpoints/rid-gpt.inference.json"),
            Path("checkpoints/rid-gpt.json"),
        ):
            if candidate.is_file():
                checkpoint = str(candidate)
                print(f"Found local model checkpoint: {checkpoint}")
                break
    model = load_checkpoint(checkpoint) if checkpoint else None
    ui = TerminalUI()
    ui.banner()
    mode = "trained model + web evidence" if model else "web-backed bootstrap"
    key_ready = bool(os.environ.get("TAVILY_API_KEY"))
    ui.panel("SESSION", [
        f"Mode       : {mode}",
        f"Checkpoint : {checkpoint or 'not installed'}",
        f"Web search : {'configured' if key_ready else 'needs TAVILY_API_KEY'}",
        "Commands   : /help  /clear  /exit",
    ])
    if not model:
        ui.line(ui.paint("  FIRST RUN", "1;38;5;214"))
        ui.line("  No trained RID-GPT weights were found.")
        ui.line("  Train with: RIDGPT train --text PATH --steps N")
    if not key_ready:
        ui.line(ui.paint("  Setup needed:", "1;38;5;214") + " export TAVILY_API_KEY=your_key")
        ui.line("  You can explore commands now; web questions need this key.")
    chatbot = RIDChatbot(
        TavilySearchProvider(), model=model,
        max_results=args.max_results, max_new_tokens=args.max_new_tokens,
    )
    while True:
        try:
            question = input("\n" + ui.prompt()).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return
        command = question.lower()
        if command in {"/exit", "/quit", "exit", "quit"}:
            print("Goodbye.")
            return
        if command == "/help":
            ui.panel("COMMANDS", ["/help     show this command guide", "/clear    clear conversation context", "/exit     quit RID-GPT", "RIDGPT train --help    training options", "RIDGPT evaluate --help evaluation options"])
            continue
        if command == "/clear":
            chatbot.history.clear()
            print("Conversation context cleared.")
            continue
        if not question:
            continue
        try:
            response = chatbot.ask(question)
        except WebSearchError as exc:
            print(f"RID-GPT search error: {exc}")
            continue
        source_label = {
            "rid-gpt": "RID-GPT model", "tavily": "Tavily web answer",
            "retrieval": "retrieved source excerpts", "none": "no supporting evidence",
        }.get(response.answer_source, response.answer_source)
        ui.line(ui.paint(f"\n  RIDGPT / {source_label}", "1;38;5;45"))
            ui.line(response.answer)
        if response.sources:
            ui.line(ui.paint("\n  SOURCES", "1;38;5;214"))
            for index, source in enumerate(response.sources, 1):
                ui.line(f"  [{index}] {source.title} — {source.url}")


def main(argv=None):
    """Unified RID-GPT CLI; launching without arguments starts interactive chat."""
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        argv = ["chat"]
    parser = argparse.ArgumentParser(
        prog="RIDGPT", description="RID-GPT — a language-model CLI built with RIDPy",
        epilog=(
            "Examples:\n  rid-gpt chat\n"
            "  rid-gpt train --text data/corpus.txt --steps 500\n"
            "  rid-gpt train --text data/corpus.txt --resume --steps 200\n"
            "  rid-gpt generate --checkpoint checkpoints/rid-gpt.inference.json --prompt 'Hello'\n"
            "  rid-gpt evaluate --checkpoint checkpoints/rid-gpt.inference.json --prompts data/prompts.txt"
        ), formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version="RID-GPT 0.1.0")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("chat", "start an interactive web-backed chat session"),
        ("prepare-corpus", "validate, deduplicate and split conversational JSONL"),
        ("train", "train or resume a model and write a reproducibility run"),
        ("generate", "generate text from a checkpoint"),
        ("evaluate", "run held-out and prompt-based evaluation"),
    ):
        subparsers.add_parser(name, help=help_text, add_help=False)
    args, remainder = parser.parse_known_args(argv)
    {"chat": chat_main, "prepare-corpus": prepare_corpus_main, "train": train_main, "generate": generate_main, "evaluate": evaluate_main}[args.command](remainder)
