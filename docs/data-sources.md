# RID-GPT curated training data

## Initial source: OpenAssistant OASST1

RID-GPT's first curated conversational source is
[OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1).
The Hugging Face dataset card identifies the dataset as Apache-2.0 and
describes it as a human-generated assistant-style conversation corpus.

The importer:

- resolves and records the exact Hugging Face dataset commit before loading;
- uses the source's official `train` and `validation` splits separately;
- keeps English messages only;
- excludes deleted, synthetic, unreviewed, and non-exportable messages;
- reconstructs one deterministic longest root-to-leaf conversation path per
  message tree, preferring lower response ranks when paths tie;
- removes exact duplicate conversations and checks for exact train/validation
  content overlap;
- writes UTF-8 JSONL plus a manifest containing source revision, license,
  filtering policy, record counts, and SHA-256 hashes.

The importer does not redistribute the upstream dataset inside this repository.
It downloads it when explicitly run by the user.

### Install the optional importer dependency

```bash
python -m pip install -e ".[corpus]"
```

### Build the local corpus

```bash
python -m rid_gpt.oasst1 --output-dir data/oasst1
```

### Train RID-GPT on the curated split

```bash
rid-gpt train \
  --text data/oasst1/train.jsonl \
  --validation-text data/oasst1/validation.jsonl \
  --data-format conversations \
  --steps 1000 \
  --seed 17 \
  --checkpoint checkpoints/rid-gpt.oasst1.training.json
```

### Dataset citation and license

- Dataset: OpenAssistant Conversations Dataset (OASST1)
- Dataset card/license: Apache-2.0
- Dataset repository: https://huggingface.co/datasets/OpenAssistant/oasst1
- Paper: https://arxiv.org/abs/2304.07327

Keep the generated `manifest.json` with any copied or redistributed corpus
artifacts. Check the upstream dataset card and repository license at the
recorded revision before redistribution. The dataset's license does not imply
that a model trained on it is accurate, safe, or broadly capable.

## Limitations and next data stage

OASST1 is conversational instruction data, not a broad general-purpose
pretraining corpus. It is English-only in this initial RID-GPT import. A
separate public-domain text source and a separately maintained, decontaminated
benchmark are still needed before making broad language-quality claims.
