# RID Brain: Learn, Improve, Evolve

Status: engineering architecture and acceptance contract. The first evidence-gated evolution registry is implemented in `src/rid_gpt/brain.py`; the tokenizer/model/training upgrades and measured capability qualification remain in progress. This document does not claim that the current checkpoint has useful language understanding.

## Product boundary

RID Brain is the learning and model-lifecycle core built on RIDPy. RID-GPT is its first language-model application. Keep all RID-GPT-specific model, corpus, training, evaluation, and runtime code in this repository. Reusable tensor, neural-network, transformer, autodiff, and optimizer primitives belong in the official RIDPy repository only when a demonstrated framework-level gap requires them.

A brain is not a single class or a larger parameter count. It is a reproducible lifecycle joining data, tokenizer, model, objective, optimizer, evaluation, checkpoint lineage, and controlled promotion.

## Three capabilities

### LEARN

The learning pipeline must:
- ingest licensed, documented corpora with source URL, license, retrieval date, content hash, language, and filtering history;
- normalize, deduplicate, and split at document/conversation boundaries before tokenizer fitting;
- train a deterministic byte-fallback subword tokenizer on training data only, preserving byte-token compatibility for legacy checkpoints;
- train a causal language model and, separately, supervised conversation examples with loss applied only to assistant targets;
- save model, tokenizer, optimizer moments, scheduler, global step, random seed/state, corpus manifest, and software revision in a versioned atomic checkpoint;
- support exact resume and prove resumed training matches uninterrupted training under deterministic settings.

### IMPROVE

The improvement loop must:
- run fixed, versioned held-out evaluations for continuation, context-grounded QA, summarization, instruction following, and basic concept/relationship tasks;
- record token-level loss/perplexity as diagnostics, not as a semantic quality verdict;
- save generated samples using fixed prompts, decoding settings, and seeds;
- measure repetition, lexical diversity, prompt adherence, grounded correctness, and human readability separately;
- compare a candidate with the current champion on identical held-out material;
- reject a candidate that improves one metric while causing a critical regression in another;
- retain all run manifests, checkpoints, samples, reviewer scores, and decisions.

### EVOLVE

The evolution controller must:
- maintain immutable model-generation identities and parent-checkpoint lineage;
- change one experimental factor at a time where possible (tokenizer, corpus, context, width/depth, attention, optimizer, schedule, precision);
- promote a candidate only after automated tests, numerical checks, fixed benchmark comparisons, and human review pass;
- retain rollback to the prior champion and never overwrite its checkpoint;
- use explicit versioned migrations for checkpoint or tokenizer format changes;
- track capability boundaries in the model card and never infer general intelligence from training loss.

## Proposed brain architecture

```text
RID Brain
├── Data Steward
│   ├── source/license manifest
│   ├── normalization and deduplication
│   └── document/conversation split
├── Representation
│   ├── byte-fallback BPE tokenizer
│   └── tokenizer fingerprint and vocabulary
├── Neural Core
│   ├── token + position representation
│   ├── causal Transformer blocks
│   ├── normalization / attention / MLP
│   └── language-model head
├── Learning Engine
│   ├── causal next-token objective
│   ├── assistant-only supervised objective
│   ├── RID autodiff and gradient checks
│   └── AdamW, clipping, scheduler
├── Memory of Experiments
│   ├── manifests and hashes
│   ├── resumable checkpoints
│   └── generated samples and evaluations
└── Evolution Controller
    ├── champion/candidate registry
    ├── regression and promotion gates
    └── lineage and rollback
```

## Neural-core upgrade policy

Do not replace the current neural network, Transformer, autodiff, or optimizer solely because a newer design exists. Establish correctness and performance baselines first.

Candidate changes, each requiring isolated ablation and parity tests:
1. Pre-normalized Transformer blocks and stable residual initialization.
2. Rotary positional embeddings and configurable context lengths.
3. SwiGLU feed-forward blocks and tied input/output embeddings.
4. Numerically stable fused cross-entropy using integer targets, avoiding the current dense one-hot target allocation.
5. AdamW, gradient clipping, warmup plus cosine decay, and optional gradient accumulation.
6. Autodiff finite-difference checks for every operation used by the model, including attention, normalization, softmax/log-softmax, and tensor broadcasting.
7. Memory/performance profiling before adding kernels, mixed precision, or a different attention implementation.

Any primitive missing from RIDPy must first be specified and tested in RIDPy itself. RID-GPT must not vendor a second tensor/autodiff runtime or add mandatory PyTorch/TensorFlow/NumPy dependencies.

## Staged implementation and gates

### Gate A — sound foundation
- Integrate tokenizer identity through model config, training, generation, evaluation, chat, and checkpoint load/save.
- Preserve loading and inference for existing byte-token checkpoints.
- Add Unicode, deterministic tokenizer, corrupted-checkpoint, and mismatch tests.
- Fix target-mask loss so unsupervised prompt tokens contribute exactly zero gradient.
- Add gradient finite-difference tests and stable integer-target cross-entropy.
- Require Python 3.10–3.14 CI.

### Gate B — useful basic understanding
- Build a licensed, curated, multi-domain corpus with deduplication and train/validation/test separation by source document.
- Add short factual/contextual, summarization, instruction, concept-definition, and relation examples with answer keys or supplied evidence.
- Train the tokenizer only on the training split.
- Train a small model and record fixed-prompt outputs. A small model may learn narrow tasks; do not claim broad understanding unless held-out tests demonstrate it.
- Have two independent reviewers score at least 10 unselected outputs using the existing generation-quality acceptance protocol.

### Gate C — controlled architecture experiments
- Compare byte tokenizer against BPE on matched data and token/compute budgets.
- Compare context, width/depth, normalization, positional encoding, MLP, optimizer, and schedule with one controlled change per run.
- Use at least three seeds for material architecture claims where compute permits; report mean and spread.
- Evaluate on an untouched source-held-out test set and fixed prompts.
- Keep the current baseline and every candidate immutable.

### Gate D — evolution and release
- Implement champion/candidate promotion, regression thresholds, lineage, and rollback.
- Publish model card, data provenance, limitations, reproducibility manifest, and tested runtime requirements.
- Only describe the brain as having a demonstrated capability when the corresponding held-out and human-review evidence passes.

## Non-negotiable acceptance rules

- No data with unclear rights or provenance in a release training corpus.
- No train/test contamination, including tokenizer fitting on held-out data.
- No model-quality pass based only on training loss, validation loss, or perplexity.
- No silent external model fallback in RID-GPT inference.
- No automatic promotion of a candidate without the recorded gates.
- No release or tag without explicit release authorization.
- The current byte-level Alice baseline remains the historical baseline and is not retroactively relabeled as a capable assistant.

## Current known blockers

- The inspected byte-level Alice baseline generated mostly incoherent text and fails the human-readable generation acceptance protocol.
- The existing BPE tokenizer work in PR #7 has not yet been wired through the complete training/inference/checkpoint lifecycle.
- PR #9 contains substantial CLI, data, and resume work but is far behind and diverged from current main; it must be reconciled selectively, not merged wholesale.
- PR #14 compares byte-level model configurations only and does not establish that BPE or conversation training improves generation.
- The existing fixed prompt file has only five continuation prompts; the acceptance suite requires a broader task mix and at least ten reviewed samples.
