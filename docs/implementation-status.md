# Implementation status

## Baseline architecture

RID-GPT is a byte-level autoregressive decoder model built exclusively on the public RIDPy package API plus its documented transformer and optimizer modules.

The model pipeline is:

1. UTF-8 bytes become token IDs in the fixed 256-token vocabulary.
2. RIDPy embedding and sinusoidal position encoding produce sequence representations.
3. A causal Transformer encoder stack prevents each position from attending to future positions.
4. A vocabulary projection produces next-token logits.
5. Log-softmax cross-entropy supplies the training objective; RIDPy Adam updates model parameters.

## Verification gates

- Unit tests must cover tokenization, forward shape, gradient propagation, parameter updates, checkpoint round trips, and generation.
- GitHub Actions must pass on Python 3.10 through 3.14.
- A successful test suite is not evidence of language quality. Quality claims require a reproducible corpus, held-out loss/perplexity, and sample evaluation.
- Checkpoints currently contain model configuration and parameters, not optimizer state; they support inference restoration, not exact optimizer-state training resumption.

## Repository boundary

RID-GPT code stays in this repository. If a required behavior is missing or incorrect in RIDPy, reproduce it with a focused test in the official RID repository, fix and qualify it there, publish a compatible RIDPy release, and only then update this dependency.
