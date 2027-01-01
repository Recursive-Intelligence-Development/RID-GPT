"""Command-line entry points for training, generation, and evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

from .checkpoint import load_checkpoint, load_training_checkpoint, save_checkpoint
from .config import GPTConfig
from .data import split_text
from .evaluation import evaluate, perplexity
from .generation import generate
from .model import GPTLanguageModel
from .text_evaluation import evaluate_prompts
from .tokenizer import ByteTokenizer
from .training import train


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def train_main():
    parser = argparse.ArgumentParser(description="Train or resume a RID-GPT experiment")
    parser.add_argument("--text", required=True, help="UTF-8 corpus file")
    parser.add_argument("--checkpoint", default="checkpoints/rid-gpt.json")
    parser.add_argument("--steps", type=int, default=100, help="Additional steps to run")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=32)
    parser.add_argument("--model-dim", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--evaluation-batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--experiment-name", default="baseline")
    parser.add_argument("--resume", action="store_true", help="Resume model and Adam state from --checkpoint")
    parser.add_argument("--initialize-from", help="Warm-start weights from an accepted checkpoint; starts a new optimizer/corpus lineage")
    args = parser.parse_args()
    if args.resume and args.initialize_from:
        parser.error("--resume and --initialize-from cannot be used together")

    corpus_text = Path(args.text).read_text(encoding="utf-8")
    training_text, validation_text = split_text(corpus_text, args.validation_fraction)
    config = GPTConfig(
        context_length=args.context_length, model_dim=args.model_dim,
        heads=args.heads, layers=args.layers,
        feedforward_dim=args.model_dim * 2, seed=args.seed,
    )
    tokenizer = ByteTokenizer()
    if min(len(tokenizer.encode(training_text)), len(tokenizer.encode(validation_text))) <= config.context_length:
        parser.error("training and validation splits must both exceed --context-length")
    corpus_hash = _sha256(corpus_text)
    training_hash = _sha256(training_text)
    validation_hash = _sha256(validation_text)
    optimizer = None
    start_step = 0
    parent_checkpoint_sha256 = None

    if args.resume:
        try:
            model, optimizer, state = load_training_checkpoint(args.checkpoint)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"cannot resume checkpoint: {exc}")
        expected = {
            "corpus_sha256": corpus_hash,
            "training_sha256": training_hash,
            "validation_sha256": validation_hash,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "validation_fraction": args.validation_fraction,
            "evaluation_batches": args.evaluation_batches,
            "experiment_name": args.experiment_name,
        }
        if model.config.to_dict() != config.to_dict():
            parser.error("resume model configuration differs from checkpoint")
        for key, value in expected.items():
            if state.get(key) != value:
                parser.error(f"resume {key} differs from checkpoint; use the original experiment settings")
        if optimizer.learning_rate != args.learning_rate:
            parser.error("resume learning rate differs from checkpoint")
        start_step = optimizer.step_count
        parent_checkpoint_sha256 = state.get("parent_checkpoint_sha256")
    elif args.initialize_from:
        try:
            model = load_checkpoint(args.initialize_from)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"cannot initialize from checkpoint: {exc}")
        parent_config = model.config.to_dict()
        requested_config = config.to_dict()
        parent_config.pop("seed", None)
        requested_config.pop("seed", None)
        if parent_config != requested_config:
            parser.error("warm-start model dimensions/configuration must match the parent checkpoint")
        # The successor keeps the parent's weights but starts a fresh optimizer
        # because the training corpus/mixture is allowed to change between rounds.
        model.config = config
        parent_checkpoint_sha256 = hashlib.sha256(Path(args.initialize_from).read_bytes()).hexdigest()
    else:
        model = GPTLanguageModel(config)

    history, optimizer = train(
        model, training_text, steps=args.steps, batch_size=args.batch_size,
        learning_rate=args.learning_rate, seed=args.seed,
        validation_text=validation_text, evaluation_batches=args.evaluation_batches,
        optimizer=optimizer, start_step=start_step,
    )
    validation_loss = evaluate(
        model, validation_text, batch_size=args.batch_size,
        batches=args.evaluation_batches, seed=args.seed + 10_000,
    )
    total_steps = optimizer.step_count
    state = {
        "experiment_name": args.experiment_name,
        "corpus_sha256": corpus_hash,
        "training_sha256": training_hash,
        "validation_sha256": validation_hash,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "validation_fraction": args.validation_fraction,
        "evaluation_batches": args.evaluation_batches,
        "steps_completed": total_steps,
        "learning_rate": args.learning_rate,
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
        "initialization": "warm_start_weights_new_optimizer" if parent_checkpoint_sha256 else "from_scratch",
    }
    save_checkpoint(model, args.checkpoint, optimizer=optimizer, training_state=state)
    report = {
        "format": "rid-gpt-experiment-report-v2",
        **state,
        "training_bytes": len(tokenizer.encode(training_text)),
        "validation_bytes": len(tokenizer.encode(validation_text)),
        "config": config.to_dict(),
        "steps_this_run": args.steps,
        "final_training_loss": history[-1],
        "validation_loss": validation_loss,
        "validation_perplexity": perplexity(validation_loss),
        "checkpoint": str(args.checkpoint),
        "resume": args.resume,
    }
    report_path = Path(args.checkpoint).with_suffix(Path(args.checkpoint).suffix + ".training.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"experiment={args.experiment_name} steps_completed={total_steps}")
    print(f"saved resumable checkpoint: {args.checkpoint}")
    print(f"saved experiment report: {report_path}")
    print(f"held-out loss={validation_loss:.6f} perplexity={perplexity(validation_loss):.4f}")


def generate_main():
    parser = argparse.ArgumentParser(description="Generate text from RID-GPT")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    model = load_checkpoint(args.checkpoint)
    tokenizer = ByteTokenizer()
    output = generate(model, tokenizer.encode(args.prompt), args.tokens)
    print(tokenizer.decode(output))


def evaluate_main():
    parser = argparse.ArgumentParser(description="Evaluate generated RID-GPT continuations")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompts", required=True, help="JSON file containing a fixed list of prompts")
    parser.add_argument("--output", default="evaluation/generated-samples.json")
    parser.add_argument("--tokens", type=int, default=160)
    args = parser.parse_args()
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    result = evaluate_prompts(load_checkpoint(args.checkpoint), prompts, max_new_tokens=args.tokens)
    result["checkpoint_sha256"] = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    result["prompts_sha256"] = _sha256(json.dumps(prompts, ensure_ascii=False, separators=(",", ":")))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(f"saved generated samples and diagnostics: {destination}")
    print("Automated metrics are diagnostics; complete the included human review checklist.")


def compare_main():
    parser = argparse.ArgumentParser(description="Compare held-out results from RID-GPT experiment reports")
    parser.add_argument("reports", nargs="+", help="One or more *.training.json experiment reports")
    parser.add_argument("--output", default="evaluation/experiment-comparison.json")
    args = parser.parse_args()
    experiments = []
    for report_path in args.reports:
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        experiments.append({
            "name": report.get("experiment_name", Path(report_path).stem),
            "corpus_sha256": report.get("corpus_sha256"),
            "seed": report.get("seed"),
            "steps_completed": report.get("steps_completed"),
            "validation_loss": report.get("validation_loss"),
            "validation_perplexity": report.get("validation_perplexity"),
            "report": str(report_path),
        })
    experiments.sort(key=lambda item: (
        float("inf") if item["validation_loss"] is None else item["validation_loss"]
    ))
    output = {
        "format": "rid-gpt-experiment-comparison-v1",
        "ranking_basis": "lowest held-out cross-entropy; compare only matching corpus hashes",
        "experiments": experiments,
        "comparable_groups": {},
    }
    for item in experiments:
        output["comparable_groups"].setdefault(item["corpus_sha256"], []).append(item["name"])
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"saved comparison: {destination}")
    for item in experiments:
        print(f"{item['name']}: validation_loss={item['validation_loss']} perplexity={item['validation_perplexity']}")


def chat_main():
    """Run local RID-GPT chat with explicitly requested optional web search."""
    from .chat import RIDChatbot
    from .web_search import TavilySearchProvider, WebSearchError

    parser = argparse.ArgumentParser(description="Chat with a local RID-GPT checkpoint; use /search for internet access")
    parser.add_argument("--checkpoint", help="Optional trained RID-GPT checkpoint")
    parser.add_argument("--max-results", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()
    model = load_checkpoint(args.checkpoint) if args.checkpoint else None
    provider = TavilySearchProvider()
    chatbot = RIDChatbot(
        provider, model=model, max_results=args.max_results,
        max_new_tokens=args.max_new_tokens, temperature=args.temperature,
        top_k=args.top_k,
    )
    if model is not None:
        print("RID-GPT local checkpoint mode. Use /search <query> to request web evidence.")
    elif getattr(provider, "api_key", None):
        print("RID-GPT ready. Use /search <query> for Tavily web answers; local generation needs --checkpoint.")
    else:
        print("RID-GPT ready. Local generation needs --checkpoint; /search needs TAVILY_API_KEY.")
    print("Commands: /help, /clear, /search <query>, /exit")

    while True:
        try:
            entered = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return

        command = entered.lower()
        if command in {"/exit", "/quit", "exit", "quit"}:
            print("Goodbye.")
            return
        if command == "/help":
            print("Commands: /help shows this message; /clear clears history; /search <query> explicitly searches the web; /exit quits.")
            print("Normal messages use the local checkpoint. Web search requires TAVILY_API_KEY.")
            continue
        if command == "/clear":
            chatbot.history.clear()
            print("Conversation history cleared.")
            continue
        use_web = command == "/search" or command.startswith("/search ")
        if use_web:
            if command == "/search" or not entered[len("/search"):].strip():
                print("Usage: /search <query>")
                continue
            question = entered[len("/search"):].strip()
        else:
            if command.startswith("/"):
                print("Unknown command. Use /help to see available commands.")
                continue
            question = entered
        if not question:
            continue

        try:
            response = chatbot.ask(question, use_web=use_web)
        except WebSearchError as exc:
            print(f"RID-GPT error: {exc}")
            continue

        label = {
            "rid-gpt": "RID-GPT model",
            "rid-gpt-local": "RID-GPT local model",
            "tavily": "Tavily web answer",
            "retrieval": "retrieved source excerpts",
            "none": "no supporting evidence",
        }.get(response.answer_source, response.answer_source)
        print(f"\nRID-GPT ({label})> {response.answer}")
        if response.sources:
            print("\nSources:")
            for index, source in enumerate(response.sources, 1):
                print(f"[{index}] {source.title} — {source.url}")
