# RID-GPT

RID-GPT is the first language-model implementation built with RIDPy. Its model, tokenizer, training, evaluation, and chat code are maintained in this repository, separately from the official RID framework repository.

**Learn. Improve. Evolve.**

## Model baseline

- UTF-8 byte tokenizer with a fixed 256-token vocabulary.
- Decoder-only Transformer using RIDPy token embeddings, sinusoidal positions, causal self-attention, and a vocabulary projection.
- Next-token cross-entropy objective expressed with RID tensor operations.
- Adam training, resumable JSON checkpoints, and greedy autoregressive generation.

This is a compact trainable baseline, not a pretrained general-purpose assistant or a claim of ChatGPT-scale capability.

## Private browser inference (in progress)

RID-GPT is being moved toward on-device inference so users do not need to keep a Python inference server running. A trained Python checkpoint can be exported to a versioned `.ridgpt` artifact:

```bash
rid-gpt-export-browser --checkpoint checkpoints/model.json --output web/models/model.ridgpt
```

The browser runtime includes a JavaScript float64 reference implementation, a WebAssembly float64 Transformer backend, and an initial hybrid WebGPU backend. The WASM module performs linear projections, layer normalization, and causal attention in WebAssembly; JavaScript marshals tensors and orchestrates the layer graph. CI compiles the module from `wasm/kernels.c` and checks CPU/WASM logits and greedy-generation parity. The website selects WebGPU after runtime parity checks, otherwise uses WASM after its own parity checks, and finally falls back to the JavaScript reference. The browser benchmark harness is exposed as `RIDGPTBenchmark.run({ cpu, wasm, webgpu }, prompts)`; real-device WebGPU qualification and representative performance measurements remain outstanding. The website supports local file loading, cancellable model downloads, a separate public-model cache, and local conversation clearing. No trained model is bundled or advertised as a capable chatbot.

The browser model artifact is a public static download. Prompts and generated responses stay on-device in local mode. Optional remote mode requires a personal endpoint with a strong bearer token and exact-origin CORS; the browser keeps the token in memory only. The endpoint operator must configure `RID_GPT_API_TOKEN` (at least 32 characters) and `RID_GPT_ALLOWED_ORIGINS`. A unique URL is not authentication. Users should only download model artifacts from a source they trust.

## Web-backed chatbot

RID-GPT uses RIDPy's function-tool execution API to call a web-search provider and return source snippets and URLs. The search adapter currently uses Tavily:

```bash
export TAVILY_API_KEY="your-tavily-api-key"
rid-gpt-chat
```

Without a checkpoint, the chatbot runs in web-answer bootstrap mode and labels Tavily's answer as such. With a checkpoint, it includes retrieved evidence in the model prompt and labels the response as RID-GPT-generated. Model-generated factual answers still require evaluation against their cited sources.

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

RID-GPT consumes RIDPy as its model-development and tool-execution framework. The generic tool registry belongs in the official RID repository; the Tavily integration, chat orchestration, tokenizer, model, training, evaluation, and interface belong here. **Never put RID-GPT implementation files into the official RID repository.**

Until RIDPy 3.1.0 is published, CI installs the exact merged RIDPy framework source archive to verify integration.

## Install

After RIDPy 3.1.0 is published:

```bash
python -m pip install -e ".[dev]"
```

## Verification

GitHub Actions qualifies software across Python 3.10–3.14. Passing tests verifies software behavior, not language quality. Quality claims require documented training data, reproducible runs, held-out metrics, and human inspection of generated text.
