"""Command-line entry points."""

import argparse
import hashlib
import json
from pathlib import Path

from .checkpoint import load_checkpoint, save_checkpoint
from .config import GPTConfig
from .data import split_text
from .evaluation import evaluate, perplexity
from .generation import generate
from .model import GPTLanguageModel
from .tokenizer import ByteTokenizer
from .training import train


def train_main():
    parser = argparse.ArgumentParser(description="Train and evaluate a small RID-GPT language model")
    parser.add_argument("--text", required=True, help="UTF-8 corpus file; split contiguously into train and validation")
    parser.add_argument("--checkpoint", default="checkpoints/rid-gpt.json")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=32)
    parser.add_argument("--model-dim", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--evaluation-batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    corpus_path = Path(args.text)
    corpus_text = corpus_path.read_text(encoding="utf-8")
    training_text, validation_text = split_text(corpus_text, args.validation_fraction)
    config = GPTConfig(
        context_length=args.context_length, model_dim=args.model_dim,
        heads=args.heads, layers=args.layers,
        feedforward_dim=args.model_dim * 2, seed=args.seed,
    )
    tokenizer = ByteTokenizer()
    if len(tokenizer.encode(training_text)) <= config.context_length:
        parser.error("training portion must contain more bytes than --context-length")
    if len(tokenizer.encode(validation_text)) <= config.context_length:
        parser.error("validation portion must contain more bytes than --context-length")

    model = GPTLanguageModel(config)
    history = train(
        model, training_text, steps=args.steps, batch_size=args.batch_size,
        learning_rate=args.learning_rate, seed=args.seed,
        validation_text=validation_text, evaluation_batches=args.evaluation_batches,
    )
    validation_loss = evaluate(
        model, validation_text, batch_size=args.batch_size,
        batches=args.evaluation_batches, seed=args.seed + 10_000,
    )
    save_checkpoint(model, args.checkpoint)
    report = {
        "format": "rid-gpt-training-report-v1",
        "corpus_sha256": hashlib.sha256(corpus_text.encode("utf-8")).hexdigest(),
        "training_bytes": len(tokenizer.encode(training_text)),
        "validation_bytes": len(tokenizer.encode(validation_text)),
        "config": config.to_dict(),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "validation_fraction": args.validation_fraction,
        "evaluation_batches": args.evaluation_batches,
        "seed": args.seed,
        "final_training_loss": history[-1],
        "validation_loss": validation_loss,
        "validation_perplexity": perplexity(validation_loss),
    }
    report_path = Path(args.checkpoint).with_suffix(Path(args.checkpoint).suffix + ".training.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"saved checkpoint: {args.checkpoint}")
    print(f"saved training report: {report_path}")
    print(f"held-out loss={validation_loss:.6f} perplexity={perplexity(validation_loss):.4f}")


def generate_main():
    parser = argparse.ArgumentParser(description="Generate text from RID-GPT")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    model = load_checkpoint(args.checkpoint)
    tokenizer = ByteTokenizer()
    prompt_ids = tokenizer.encode(args.prompt)
    output = generate(model, prompt_ids, args.tokens)
    print(tokenizer.decode(output))


def chat_main():
    """Run an interactive internet-backed RID-GPT chat session."""
    from .chat import RIDChatbot
    from .web_search import TavilySearchProvider, WebSearchError

    parser = argparse.ArgumentParser(
        description="Chat with RID-GPT using current web search results"
    )
    parser.add_argument(
        "--checkpoint",
        help="Optional trained RID-GPT checkpoint for model-generated answers",
    )
    parser.add_argument("--max-results", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    if args.checkpoint:
        model = load_checkpoint(args.checkpoint)
    else:
        model = None

    chatbot = RIDChatbot(
        TavilySearchProvider(),
        model=model,
        max_results=args.max_results,
        max_new_tokens=args.max_new_tokens,
    )
    mode = "trained RID-GPT model + web evidence" if model else "Tavily web-answer bootstrap"
    print(f"RID-GPT ({mode}). Ask a question; enter /exit to quit.")

    while True:
        try:
            question = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return
        if question.lower() in {"/exit", "/quit", "exit", "quit"}:
            print("Goodbye.")
            return
        if not question:
            continue
        try:
            response = chatbot.ask(question)
        except WebSearchError as exc:
            print(f"RID-GPT search error: {exc}")
            continue
        source_label = {
            "rid-gpt": "RID-GPT model",
            "tavily": "Tavily web answer",
            "retrieval": "retrieved source excerpts",
            "none": "no supporting evidence",
        }.get(response.answer_source, response.answer_source)
        print(f"\nRID-GPT ({source_label})> {response.answer}")
        if response.sources:
            print("\nSources:")
            for index, source in enumerate(response.sources, 1):
                print(f"[{index}] {source.title} — {source.url}")
