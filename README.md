# RID-GPT

See [CHANGELOG.md](CHANGELOG.md) for the 0.1.0 release-candidate scope and known limitations.

RID-GPT is the first language-model implementation built with RIDPy. Its model, tokenizer, training, evaluation, and chat code are maintained in this repository, separately from the official RID framework repository.

**Learn. Improve. Evolve.**

## Model baseline

- UTF-8 byte tokenizer with a fixed 256-token vocabulary.
- Decoder-only Transformer using RIDPy token embeddings, sinusoidal positions, causal self-attention, and a vocabulary projection.
- Next-token cross-entropy objective expressed with RID tensor operations.
- Adam training, resumable JSON checkpoints, and greedy autoregressive generation.

This is a compact trainable baseline, not a pretrained general-purpose assistant or a claim of ChatGPT-scale capability.

## Web-backed chatbot

RID-GPT's current web-backed chat uses a bounded Tavily search adapter and returns source snippets and URLs. It does not yet provide autonomous model-selected tool calling. The adapter currently uses Tavily:

```bash
export TAVILY_API_KEY="your-tavily-api-key"
rid-gpt-chat
```

Without a checkpoint, the chatbot runs in web-answer bootstrap mode and labels Tavily's answer as such. With a checkpoint, it includes retrieved evidence in the model prompt and labels the response as RID-GPT-generated. Model-generated factual answers still require evaluation against their cited sources.

For local-only generation, pass a trained checkpoint and leave `TAVILY_API_KEY` unset:

```bash
RIDGPT --checkpoint checkpoints/run-a.json
```

The interactive CLI starts without an API key. Use `/help`, `/clear`, and `/exit`; web-backed questions require `TAVILY_API_KEY`, while local generation requires a checkpoint. No external model provider is silently substituted.

## Train and resume

Provide a UTF-8 corpus. Training makes a deterministic contiguous held-out split and writes a report containing corpus/split hashes, seed, model and optimizer settings, completed steps, held-out loss, and perplexity.

```bash
rid-gpt-train --text data.txt --checkpoint checkpoints/run-a.json \
  --experiment-name run-a --steps 250 --context-length 32 \
  --model-dim 32 --heads 4 --layers 1 --seed 17
```

Resume from the saved Adam state and continue for another 250 steps:

```bash
rid-gpt-train --text data.txt --checkpoint checkpoints/run-a.json \
  --experiment-name run-a --steps 250 --seed 17 --resume
```

Resume validates corpus hashes, split, configuration, seed, batch size, and optimizer settings. Version 1 checkpoints remain loadable for inference; version 2 checkpoints support training resumption.

## Generated-text evaluation

The fixed prompt suite is in `experiments/prompts.json`. Evaluation saves generated continuations and diagnostic metrics:

```bash
rid-gpt-evaluate --checkpoint checkpoints/run-a.json \
  --prompts experiments/prompts.json --output evaluation/run-a-samples.json
```

Metrics include distinct-1/distinct-2, repeated 4-gram fraction, and byte entropy. They diagnose diversity and repetition; they do not measure semantic quality or factuality. Each report includes a human review checklist.

## Compare experiments

```bash
rid-gpt-compare checkpoints/run-a.json.training.json \
  checkpoints/run-b.json.training.json --output evaluation/comparison.json
```

Compare held-out loss/perplexity directly only when corpus hashes match. Keep the corpus, split, model shape, and evaluation settings fixed while changing one training variable at a time.

## Public-domain training run

GitHub Actions downloads Project Gutenberg eBook 11 (*Alice's Adventures in Wonderland*), trains the compact baseline, evaluates fixed prompts, and uploads the corpus, checkpoint, experiment report, and generated samples. Project Gutenberg public-domain status is jurisdiction-dependent; this is a reproducible benchmark rather than a general redistribution claim. See [experiment documentation](docs/experiments.md).

## Framework boundary

RID-GPT consumes the published RIDPy package for tensor, neural-network, and autodiff primitives. The tokenizer, model architecture, training, evaluation, chat orchestration, Tavily adapter, inference API, website, and installers are maintained here. **Never put RID-GPT implementation files into the official RID repository.**

CI installs RIDPy from PyPI and verifies the public runtime APIs used by this project.

## Install from source

```bash
python -m pip install .
```

For development and tests:

```bash
python -m pip install -e ".[dev]"
```

The Linux and Windows release installers are published as GitHub Release assets. Each installer verifies the downloaded source archive against the release's `SHA256SUMS` before installing. Until the first release exists, their `releases/latest/download` URLs are intentionally not live.

## Verification

GitHub Actions qualifies software across Python 3.10–3.14. Passing tests verifies software behavior, not language quality. Quality claims require documented training data, reproducible runs, held-out metrics, and human inspection of generated text.
