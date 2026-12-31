# Implementation status

## Model baseline

RID-GPT is a trainable UTF-8 byte-level causal Transformer implemented with RIDPy. It is not pretrained and no ChatGPT-scale capability is claimed. No checkpoint is bundled with the source distribution.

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
- The public-domain benchmark has a quality gate for whitespace-only, near-zero-diversity, and severe repetition outputs. Do not claim generated-text quality until that gate passes and human review supports the claim.

## Chat and internet access

- The CLI supports local checkpoint generation without web credentials.
- `/help`, `/clear`, and `/exit` work without an API key.
- Optional web access is invoked explicitly with `/search <query>` and uses a bounded Tavily adapter that prints source URLs. Ordinary messages never trigger a web request. Without a checkpoint, search answers are attributed to Tavily; with a checkpoint, the model generates from retrieved evidence.
- Autonomous model-selected tool calling and arbitrary command execution are not implemented.

## Website and inference API

- `web/` contains the responsive static website, logo, and robot artwork.
- GitHub Pages serves the website only; it does not host the model or inference service.
- `server/rid_gpt_api.py` provides a separate FastAPI service for a user-supplied trained checkpoint.
- CORS is deny-by-default and must be configured for the exact website origin.
- The API has no built-in authentication or rate limiting. Keep it private or use an authenticated, rate-limited reverse proxy before public exposure.

## Installation and release

- Linux and Windows installers create isolated Python environments and launch the `RIDGPT` CLI.
- Installers verify the downloaded source archive against the release's SHA-256 checksum manifest.
- CI targets Python 3.10–3.14 and exercises source builds, website scripts, package tests, and clean-runner installer paths.
- A tag-driven GitHub Release workflow builds the source archive and publishes both installers and `SHA256SUMS`.
- No release tag or public release is created by this candidate PR.

## Repository boundary

RID-GPT model, tokenizer, training, evaluation, chat, website, inference API, and installers remain exclusively in this repository. RIDPy is consumed as a dependency; no RID-GPT implementation is added to the official RID repository.
