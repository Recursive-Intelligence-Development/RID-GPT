# RID-GPT

See [CHANGELOG.md](CHANGELOG.md) for the 0.1.0 release-candidate scope and known limitations.

RID-GPT is the first language-model implementation built with RIDPy. Its model, tokenizer, training, evaluation, and chat code are maintained in this repository, separately from the official RID framework repository.

**Learn. Improve. Evolve.**

## Model baseline

- UTF-8 byte tokenizer remains the compatibility default; an optional deterministic byte-fallback BPE tokenizer supports learned subword vocabularies.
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

Resume validates corpus hashes, split, configuration, seed, batch size, optimizer settings, and tokenizer identity when recorded. Version 1 and 2 byte-tokenizer checkpoints remain loadable; version 2 supports training resumption. Version 3 checkpoints store the tokenizer definition and fingerprint for reproducible BPE inference and resume.

For a controlled subword-tokenizer run, choose BPE explicitly. The tokenizer is fitted only on the training split; held-out text is never used to learn merges:

```bash
rid-gpt-train --text data.txt --checkpoint checkpoints/bpe-run.json \
  --experiment-name bpe-run --tokenizer bpe --vocab-size 1024 \
  --steps 250 --context-length 64 --model-dim 64 --heads 4 --layers 2 --seed 17
```

BPE is an experimental configuration choice, not a proven quality improvement. Compare it with the byte baseline using matched data, compute, fixed prompts, and human review.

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

## Conversational learning

Install the optional corpus tools and curate the English OASST1 conversation dataset:

```bash
python -m pip install -e ".[corpus]"
rid-gpt-prepare-oasst1 --output-dir data/oasst1
```

The curation step pins the resolved source revision, retains English messages that are non-deleted, non-synthetic, review-approved, and ready for export, and keeps the dataset's official train/validation splits separate by conversation tree. It selects a deterministic conversation path per tree and writes a provenance/license manifest. OASST1 is published under Apache-2.0; retain the source attribution and manifest when redistributing derived data.

RID Brain uses two training stages:

1. **Base language pretraining** on rendered training conversations with a BPE tokenizer fitted only on the training split.
2. **Assistant-only fine-tuning** on role-tagged conversations. User/system messages provide context; only assistant message bodies contribute to loss.

The OASST1 workflow runs both stages, then generates the fixed ten-prompt evaluation suite:

```bash
rid-gpt-train-conversations \
  --init-checkpoint checkpoints/rid-gpt-oasst1-base.json \
  --train data/oasst1/train.jsonl \
  --validation data/oasst1/validation.jsonl \
  --checkpoint checkpoints/rid-gpt-oasst1-finetuned.json \
  --steps 500 --batch-size 2 --context-length 64 \
  --model-dim 64 --heads 4 --layers 2 \
  --tokenizer bpe --seed 17
```

Checkpoints preserve the tokenizer, Adam moments, step count, data hashes, selected conversation counts, tokenizer-fit provenance, and training configuration. Add `--resume --init-checkpoint [same base checkpoint]` to continue fine-tuning with the same base model and data. The base checkpoint is not modified.

This pipeline is a path toward basic conversational competence, not proof of general understanding. Evaluate on held-out conversations and fixed task prompts, inspect generated text, and complete the two-reviewer quality protocol before making capability claims.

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
