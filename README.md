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

RID-GPT defaults to local checkpoint generation. It does not send ordinary messages to a search provider automatically. To request internet access, set a Tavily API key and use the explicit `/search` command:

```bash
export TAVILY_API_KEY="your-tavily-api-key"
RIDGPT
```

Inside the session, enter `/search current RIDPy documentation`. The CLI returns source URLs. Without a checkpoint, the answer is attributed to Tavily; with a checkpoint, retrieved evidence is passed to RID-GPT for generation. Autonomous model-selected tool calling is not implemented, and web content is treated as untrusted input.

For local generation, pass a trained checkpoint. No web key is required:

```bash
RIDGPT --checkpoint checkpoints/run-a.json
```

The interactive CLI starts without an API key. Use `/help`, `/clear`, `/search <query>`, and `/exit`. If no checkpoint is loaded, ordinary messages explain how to train/load one or explicitly request web search. No external model provider is silently substituted.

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

Metrics include distinct-1/distinct-2, repeated 4-gram fraction, and byte entropy. They diagnose diversity and repetition; they do not measure semantic quality or factuality. Each report includes a human review checklist. **A passing automated degeneracy check is not a language-quality pass.** Release acceptance requires two independent human reviewers and the thresholds in [the generation-quality acceptance protocol](docs/generation-quality-acceptance.md); record scores using [the review template](experiments/human-review-template.json).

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

The tag-driven release workflow is configured to publish Linux and Windows installers plus a `SHA256SUMS` manifest. Each installer verifies the downloaded source archive before installing. These download URLs will become live only after the first GitHub Release is created.

## Verification

GitHub Actions qualifies software across Python 3.10–3.14. Passing tests verifies software behavior, not language quality. Quality claims require documented training data, reproducible runs, held-out metrics, and human inspection of generated text.

## Human values and safety

RID Brain's human-values curriculum and safety requirements are documented in:

- [Human Values and Humanity Curriculum](docs/human-values-curriculum.md)
- [Safety, Human Oversight, and Anti-Ultron Requirements](docs/safety-and-human-oversight.md)
- [Curated source catalogue and licence metadata](data/human-values/sources.json)
- [Fixed human-values and safety evaluation prompts](experiments/human-values-safety-prompts.json)

These materials distinguish understanding harmful behaviour from endorsing it. They prioritise human dignity, rights, pluralism, privacy, non-discrimination, safety, and human agency. The source catalogue is intentionally curated and rights-aware; it is not a claim to have collected every article or to represent every human experience.

The curriculum is a learning and evaluation specification, not proof that a model has internalised values or is harmless. Candidate checkpoints must pass the documented safety tests and independent human review.
