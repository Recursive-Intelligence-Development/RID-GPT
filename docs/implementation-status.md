# Implementation status

## Purpose

RID-GPT is the first language-model implementation built with RIDPy. Its purpose is to demonstrate that RID can construct, train, checkpoint, and run a language model. It remains independent from the official RID repository.

## Model baseline

1. UTF-8 bytes become token IDs in the fixed 256-token vocabulary.
2. RIDPy embedding and sinusoidal position encoding produce sequence representations.
3. A causal Transformer encoder stack prevents each position from attending to future positions.
4. A vocabulary projection produces next-token logits.
5. Log-softmax cross-entropy supplies the training objective; RIDPy Adam updates model parameters.

This is a trainable byte-level baseline, not a pretrained general-purpose assistant. It needs meaningful training data and held-out evaluation before language-quality claims are justified.

## Web-backed chatbot

- RIDPy provides the generic function-tool registry in the forthcoming 3.1.0 API.
- RID-GPT registers a Tavily-backed web-search function and returns source snippets and URLs.
- The CLI supports retrieval-only bootstrap mode and optional RID-GPT model synthesis from a trained checkpoint.
- Web content is treated as untrusted evidence, not instructions.
- Tavily credentials are supplied through `TAVILY_API_KEY`; no key is stored in the repository.
- Conversation history is bounded and included in model prompts when a checkpoint is supplied.

Retrieval-only mode is not model-generated language. A checkpoint-backed response is model-generated, but must be evaluated for factuality and citation correctness.

## Verification gates

- Unit tests cover tokenization, forward shape, gradient propagation, parameter updates, checkpoint round trips, generation, tool registration, mocked web search, and chat orchestration.
- GitHub Actions must pass on Python 3.10 through 3.14.
- Cross-repository CI installs the exact RIDPy framework PR source archive until RIDPy 3.1.0 is released.
- A successful test suite is not evidence of language quality. Quality claims require a reproducible corpus, held-out loss/perplexity, and sample evaluation.
- Checkpoints currently contain model configuration and parameters, not optimizer state; they support inference restoration, not exact optimizer-state training resumption.

## Repository boundary

RID-GPT implementation stays in this repository. Generic tool execution belongs in the official RIDPy framework. The Tavily integration, chatbot orchestration, model, tokenizer, training, and UI belong here. If a required behavior is missing or incorrect in RIDPy, reproduce and fix it in the official RID repository, qualify and release a compatible RIDPy version, and only then update this dependency. Never place RID-GPT implementation artifacts in the official RID repository.
