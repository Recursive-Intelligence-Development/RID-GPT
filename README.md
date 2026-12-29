# RID-GPT

A standalone, trainable autoregressive language model built on RIDPy. RID-GPT is maintained independently from the official RID framework repository.

## Implemented baseline

- UTF-8 byte tokenizer with a fixed 256-token vocabulary.
- Decoder-only Transformer using RIDPy token embeddings, sinusoidal positions, causal self-attention, and a vocabulary projection.
- Next-token cross-entropy objective expressed with RID tensor operations.
- Adam training loop, JSON model checkpoints, and greedy autoregressive generation.
- Unit tests and a Python 3.10–3.14 CI matrix.

This is a compact byte-level baseline, not a claim of ChatGPT-scale capability or quality. Model quality requires meaningful training data and held-out evaluation.

## Framework

RID-GPT consumes the published `ridpy` package. Framework fixes belong in the official RID repository and must be completed and released there before RID-GPT depends on them. No RID-GPT implementation files are added to the official RID repository.

## Install

```bash
python -m pip install -e ".[dev]"
```

## Train

```bash
rid-gpt-train --text data.txt --steps 500 --context-length 32 --model-dim 32 --heads 4 --layers 1
```

## Generate

```bash
rid-gpt-generate --checkpoint checkpoints/rid-gpt.json --prompt "Once upon a time" --tokens 80
```

## Verification

GitHub Actions is the source of truth for supported Python versions. Passing tests verifies software behavior, not language quality.

## Principle

Learn. Improve. Evolve.
