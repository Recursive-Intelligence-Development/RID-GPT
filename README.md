# RID-GPT

**Learn. Improve. Evolve.**

RID-GPT is a trainable language-model implementation built with RIDPy. It is developed and maintained in this repository, independently from the official RID framework repository.

The user-facing product is a **command-line application**. The CLI is the interface for installing, setting up, training, evaluating, generating text, and chatting. RID-GPT is being developed as a CLI product.

## Install

Python 3.10–3.14:

```bash
python -m pip install --upgrade ridpy
python -m pip install -e ".[dev]"
```

The install exposes one unified command, `rid-gpt`, alongside the focused compatibility commands `rid-gpt-train`, `rid-gpt-generate`, and `rid-gpt-chat`.
\nThe editable install above is for contributors working from a checkout. After the first approved public package release, end users will install RID-GPT in an isolated environment with:

```bash
python -m pip install --upgrade rid-gpt
```

The package registers `RIDGPT`, `ridgpt`, and `rid-gpt`. Running any of these without arguments starts interactive chat. The focused compatibility commands remain available for training, generation, and chat.

You can also start the CLI module directly:

```bash
python -m rid_gpt
```


## CLI

Show all commands and options:

```bash
rid-gpt --help
rid-gpt chat --help
rid-gpt train --help
rid-gpt generate --help
rid-gpt evaluate --help
```

### Chat

Start an interactive web-backed terminal session:

```bash
export TAVILY_API_KEY="your-tavily-api-key"
rid-gpt chat
```

Use a trained checkpoint to let RID-GPT generate responses from retrieved evidence:

```bash
rid-gpt chat --checkpoint checkpoints/rid-gpt.json
```

Interactive commands: `/help`, `/clear`, and `/exit`.

On first launch, RID-GPT checks the standard checkpoint locations
`checkpoints/rid-gpt.inference.json` and `checkpoints/rid-gpt.json`. If
neither exists, it explains how to train a local model and use its inference
checkpoint. The current chat bootstrap also requires `TAVILY_API_KEY` for
web-backed answers; a local model-only chat mode is not yet implemented.

Without a checkpoint, Tavily supplies a basic web-synthesized answer. RID-GPT clearly attributes that answer to Tavily; it is not presented as output from the untrained RID-GPT model. When a checkpoint is supplied, the local RID-GPT model generates the answer and the CLI prints supporting source URLs. Retrieved web content is treated as untrusted evidence, never as instructions. The Tavily API key is read from the environment and is not stored in the repository.

### Train

Provide a UTF-8 text corpus:

```bash
rid-gpt train \
  --text data/train.txt \
  --steps 500 \
  --batch-size 4 \
  --context-length 32 \
  --model-dim 32 \
  --heads 4 \
  --layers 1 \
  --learning-rate 0.001 \
  --seed 17 \
  --checkpoint checkpoints/rid-gpt.json
```

Training makes a deterministic contiguous train/validation split and reports both losses. It writes a checkpoint and a machine-readable report next to it. The report records the full corpus SHA-256, split sizes, model configuration, hyperparameters, seed, final training loss, held-out loss, and held-out perplexity.

### Prepare conversational data

RID-GPT accepts strict UTF-8 JSONL records in either prompt/completion form or
role-tagged conversation form. Duplicate normalized records are removed, the
held-out split is made at conversation boundaries, and only assistant content
bytes contribute to the supervised instruction-tuning loss.

Prepare an auditable deterministic split:

```bash
rid-gpt prepare-corpus \
  --input data/conversations.jsonl \
  --output-dir data/prepared \
  --validation-fraction 0.1 \
  --seed 17
```

Train with assistant-only supervision using the prepared split:

```bash
rid-gpt train \
  --text data/prepared/train.jsonl \
  --validation-text data/prepared/validation.jsonl \
  --data-format conversations \
  --steps 1000 \
  --seed 17 \
  --checkpoint checkpoints/rid-gpt.training.json
```

You can also pass the original JSONL file without `--validation-text`; RID-GPT
then makes the deterministic record-level split itself.

The run manifest records source hashes, deduplication counts, split sizes,
model configuration, optimizer settings, and seed. Evaluate conversation
checkpoints on a separate held-out JSONL file with
`rid-gpt evaluate --data-format conversations --text data/held-out.jsonl`.

### Generate

```bash
rid-gpt generate \
  --checkpoint checkpoints/rid-gpt.json \
  --prompt "Once upon a time" \
  --tokens 80
```

### Evaluate

Evaluate an existing checkpoint against a separate held-out text file:

```bash
rid-gpt evaluate \
  --checkpoint checkpoints/rid-gpt.json \
  --text data/held-out.txt \
  --batches 16
```

Training checkpoints now preserve model parameters, Adam first/second moments, optimizer hyperparameters, and the global step. Resuming validates the corpus hash, split, model configuration, seed, and training settings. Metrics beyond the last durable checkpoint are reconciled after an interrupted run.

Evaluate a fixed prompt/reference benchmark from JSONL. Each record contains
`prompt`, `reference`, optional `required_terms`, `category`, and human
`criteria`:

```bash
rid-gpt evaluate \
  --checkpoint checkpoints/rid-gpt.inference.json \
  --benchmark data/benchmarks/held-out.jsonl \
  --max-new-tokens 96
```

The report includes token precision/recall/F1, normalized exact match, required
term recall, generated samples, and human-review criteria. These lexical
measures are transparent diagnostics, not semantic correctness scores.

## Model baseline and qualification

- UTF-8 byte tokenizer with a fixed 256-token vocabulary.
- Decoder-only Transformer using RIDPy tensor operations.
- Next-token cross-entropy and assistant-only instruction-tuning objectives with Adam optimization.
- JSON checkpoints and greedy autoregressive generation.
- Deterministic held-out loss/perplexity, fixed-reference benchmarks, and inspectable generation reports.
- Retrieval-backed CLI chat with source attribution.

This is a compact trainable baseline, not a pretrained general-purpose assistant. Passing software tests does not demonstrate language quality. Meaningful capability claims require documented training data, reproducible training runs, held-out results, generated samples, and human-interpretable evaluation.

## Framework boundary

RID-GPT consumes RIDPy as its model-development and tool-execution framework. The generic tool registry belongs in the official RID repository; the model, tokenizer, training code, chat orchestration, Tavily adapter, and CLI belong here.

If RIDPy needs a framework correction, qualify and release it in the official RID repository first, then update this project's published PyPI dependency. **Never put RID-GPT implementation files, workflows, dependencies, or artifacts in the official RID repository.**

### Curate the first assistant-style dataset

RID-GPT can import the English subset of OpenAssistant OASST1. The importer
pins the upstream dataset revision, filters deleted/synthetic/unreviewed
records, reconstructs one deterministic conversation path per tree, and
preserves the official train/validation split. It records source provenance,
license, counts, and SHA-256 hashes in a manifest. The upstream dataset is
not committed to this repository.

Install the optional data tooling and prepare the corpus:

```bash
python -m pip install -e ".[corpus]"
python -m rid_gpt.oasst1 --output-dir data/oasst1
```

Train using its held-out split:

```bash
rid-gpt train \
  --text data/oasst1/train.jsonl \
  --validation-text data/oasst1/validation.jsonl \
  --data-format conversations \
  --steps 1000 \
  --seed 17 \
  --checkpoint checkpoints/rid-gpt.oasst1.training.json
```

See [docs/data-sources.md](docs/data-sources.md) for source, license, and
curation details. OASST1 is instruction/conversation data, not a substitute
for broad pretraining text or an independent capability benchmark.
