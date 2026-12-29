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
