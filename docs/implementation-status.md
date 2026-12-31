# Implementation status

## Model baseline

RID-GPT is a trainable UTF-8 byte-level causal Transformer implemented with RIDPy. It is not pretrained and no ChatGPT-scale capability is claimed.

## Training and experiments

- Deterministic contiguous train/held-out corpus split.
- Seeded batch selection keyed by global optimizer step.
- Version 2 resumable checkpoints persist model parameters, Adam first/second moments, Adam step, optimizer hyperparameters, model configuration, and experiment metadata.
- Resume validates corpus/split hashes and recorded experiment settings before continuing.
- Experiment reports record corpus, train split, and validation split SHA-256 hashes; seed; hyperparameters; completed steps; final training loss; held-out cross-entropy and perplexity.
- Version 1 inference checkpoints remain loadable but cannot resume training.
- Exact interrupted-versus-uninterrupted reproducibility is tested for the deterministic dropout-free baseline on the same runtime.

## Generated-text evaluation

- Fixed prompts live in `experiments/prompts.json`.
- Generated continuations are saved with checkpoint and prompt hashes.
- Diagnostic metrics include distinct-1, distinct-2, repeated 4-gram fraction, and byte entropy.
- Reports include a human review checklist for relevance, readability, coherence, repetition, and factual support.
- Automated token statistics are not a semantic or factuality score.

## Actual training benchmark

GitHub Actions downloads Project Gutenberg eBook 11, trains the baseline, evaluates fixed prompts, and uploads the corpus, checkpoint, experiment report, and generated samples as an artifact. The run artifact is the evidence of training; tests alone are not.

## Repository boundary

RID-GPT model, tokenizer, training, evaluation, and chat implementation remain exclusively in this repository. RIDPy is consumed as a dependency; no RID-GPT implementation is added to the official RID repository.
