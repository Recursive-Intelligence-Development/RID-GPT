# RID-GPT experiment workflow

## Resumable training

A v2 checkpoint stores model weights, Adam's step counter, first and second moments, optimizer hyperparameters, model configuration, and experiment metadata. The deterministic batch seed is derived from the experiment seed and global optimizer step, so resuming continues the same batch sequence.

- Initial run: `rid-gpt-train --text data.txt --checkpoint checkpoints/run-a.json --experiment-name run-a --steps 250 --seed 17`
- Resume: `rid-gpt-train --text data.txt --checkpoint checkpoints/run-a.json --experiment-name run-a --steps 250 --seed 17 --resume`

When resuming, `--steps` means additional steps. Resume rejects a changed corpus, split, model configuration, seed, batch size, evaluation batch count, experiment name, or learning rate. V1 inference checkpoints remain readable but cannot be resumed.

## Fixed-prompt generated-text evaluation

`experiments/prompts.json` is the version-controlled prompt set. Generation uses deterministic greedy decoding. The evaluator saves every continuation with checkpoint and prompt hashes:

`rid-gpt-evaluate --checkpoint checkpoints/run-a.json --prompts experiments/prompts.json --output evaluation/run-a-samples.json`

The report records the decoding strategy, temperature, top-k value, seed, distinct-1/distinct-2, repeated 4-gram fraction, and byte entropy. These are diagnostics for diversity and repetition, not semantic quality scores. Complete the human review checklist for relevance, readability, coherence, repetition, and factual support.

## Comparing experiments

`rid-gpt-compare checkpoints/run-a.json.training.json checkpoints/run-b.json.training.json --output evaluation/comparison.json`

Only compare validation loss/perplexity directly when corpus hashes match. For controlled comparisons, keep the same corpus, contiguous split, model shape, evaluation seed, and evaluation batch count while changing one training variable at a time.

## Public-domain benchmark

The GitHub Actions `public-domain-experiment` workflow downloads Project Gutenberg eBook 11 (*Alice's Adventures in Wonderland*), validates the Gutenberg boundary markers, trains the compact baseline, evaluates the fixed prompts, and uploads the corpus, checkpoint, report, and generated samples as an artifact. The corpus hash is recorded in the report. Project Gutenberg public-domain status is jurisdiction-dependent; the workflow is a reproducible benchmark, not a general redistribution claim.
