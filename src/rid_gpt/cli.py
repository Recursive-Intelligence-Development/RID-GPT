"""Command-line entry points."""

import argparse

from .checkpoint import load_checkpoint, save_checkpoint
from .config import GPTConfig
from .generation import generate
from .model import GPTLanguageModel
from .tokenizer import ByteTokenizer
from .training import train


def train_main():
    parser = argparse.ArgumentParser(description="Train a small RID-GPT language model")
    parser.add_argument("--text", required=True, help="UTF-8 training text file")
    parser.add_argument("--checkpoint", default="checkpoints/rid-gpt.json")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=32)
    parser.add_argument("--model-dim", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    config = GPTConfig(
        context_length=args.context_length, model_dim=args.model_dim,
        heads=args.heads, layers=args.layers,
        feedforward_dim=args.model_dim * 2,
    )
    model = GPTLanguageModel(config)
    history = train(
        model, open(args.text, encoding="utf-8").read(),
        steps=args.steps, batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    save_checkpoint(model, args.checkpoint)
    print(f"saved checkpoint: {args.checkpoint}; final loss={history[-1]:.6f}")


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
