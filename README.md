# RID-GPT

RID-GPT is the first language-model implementation built with RIDPy. Its purpose is to demonstrate that RID can be used to construct, train, checkpoint, and run a language model. It is maintained in this repository, separately from the official RID framework repository.

**Learn. Improve. Evolve.**

## Model baseline

- UTF-8 byte tokenizer with a fixed 256-token vocabulary.
- Decoder-only Transformer using RIDPy token embeddings, sinusoidal positions, causal self-attention, and a vocabulary projection.
- Next-token cross-entropy objective expressed with RID tensor operations.
- Adam training loop, JSON model checkpoints, and greedy autoregressive generation.

This is a compact trainable baseline, not a pretrained general-purpose assistant and not a claim of ChatGPT-scale capability. A useful conversational model still requires substantial, well-curated training data, training runs, and held-out evaluation.

## Web-backed chatbot

RID-GPT includes a retrieval-backed chat interface. It uses RIDPy's function-tool execution API to call a web-search provider and returns source snippets and URLs.

The search adapter currently uses the Tavily Search API. Configure a Tavily API key in the runtime environment:

```bash
export TAVILY_API_KEY="your-tavily-api-key"
rid-gpt-chat
```

Without a trained RID-GPT checkpoint, the chatbot runs in **web-answer bootstrap mode**: Tavily supplies a basic web-synthesized answer alongside the supporting search results. RID-GPT labels this as a Tavily answer, not as output from its own untrained model. If the provider does not return an answer, the chatbot falls back to displaying retrieved evidence.

After training and evaluating a checkpoint, enable model synthesis:

```bash
rid-gpt-chat --checkpoint checkpoints/rid-gpt.json
```

In this mode, retrieved evidence is included in the prompt and RID-GPT generates the response. The CLI labels the response as RID-GPT-generated and prints the supporting source URLs. The model's answer quality must still be evaluated against the cited sources.

## Train and evaluate

Provide a UTF-8 text corpus. The trainer creates a deterministic contiguous training/held-out split, reports training and validation cross-entropy during training, and saves a machine-readable report beside the checkpoint:

```bash
rid-gpt-train --text data.txt --steps 500 --context-length 32 --model-dim 32 --heads 4 --layers 1 --seed 17
```

The default held-out fraction is 10%. Adjust it with `--validation-fraction`; `--evaluation-batches` controls the number of deterministic held-out batches per evaluation. The report file is `checkpoints/rid-gpt.json.training.json` and records the corpus SHA-256, split sizes, model/training configuration, final training loss, held-out loss, and held-out perplexity.

Generate from the resulting checkpoint:

```bash
rid-gpt-generate --checkpoint checkpoints/rid-gpt.json --prompt "Once upon a time" --tokens 80
```

The current checkpoint format restores model parameters for inference. It does not yet save optimizer state for exact training resumption.

## Framework boundary

RID-GPT consumes RIDPy as its model-development and tool-execution framework. The generic tool registry belongs in the official RID repository; the Tavily integration, chat orchestration, tokenizer, model, training code, and user-facing interface belong here.

If RIDPy needs a framework correction, make and qualify it in the official RID repository first, release a compatible RIDPy version, and then update this repository's dependency. **Never put RID-GPT implementation files into the official RID repository.**

The current integration targets the forthcoming RIDPy 3.1.0 function-tool API. Until that release is published, this branch's CI installs the exact RIDPy framework PR source archive to verify the cross-repository integration.

## Install

After RIDPy 3.1.0 is published:

```bash
python -m pip install -e ".[dev]"
```

## Verification

GitHub Actions qualifies the software across Python 3.10–3.14. Passing tests verifies software behavior, not language quality. Model quality requires documented training data, reproducible training runs, held-out loss/perplexity, and evaluation of generated answers.
