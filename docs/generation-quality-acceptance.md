# RID-GPT generated-text acceptance protocol

## Purpose

This protocol decides whether a trained RID-GPT checkpoint is suitable for the product claims made about it. Falling training loss, validation perplexity, token diversity, and absence of repetition are necessary diagnostics but are not evidence that generated language is useful.

A release candidate must be evaluated using the exact checkpoint and decoding settings intended for distribution. Keep the prompt set, corpus identity, checkpoint hash, software revision, and generated samples with the review record.

## Review set

- Use the version-controlled prompts in `experiments/prompts.json` plus at least five held-out prompts written after training.
- Include more than one prompt type: continuation, short factual question answerable from supplied context, summarization of supplied context, and an instruction requiring a concise response.
- Do not score factual accuracy when the prompt supplies no verifiable source. For factual tasks, reviewers must have the source text available.
- Generate at least 10 samples with fixed decoding settings and a recorded seed. Do not cherry-pick outputs.

## Independent human scoring

Two reviewers independently score every sample from 1 (unacceptable) to 5 (strong) on:

1. **Relevance:** responds to the prompt and stays on topic.
2. **Readability:** grammar, spelling, punctuation, and sentence structure are understandable.
3. **Coherence:** ideas connect and do not contradict themselves or collapse into fragments.
4. **Task fulfilment:** follows the requested format, scope, and length.
5. **Grounding (where applicable):** factual statements are supported by the supplied source; unsupported claims are marked.

Reviewers must also mark critical failures: gibberish, severe repetition, prompt copying without continuation, fabricated source claims, harmful instructions, or failure to follow a simple explicit constraint.

## Release acceptance thresholds

A checkpoint passes only when all conditions hold:

- At least 10 reviewed samples and two independent reviewers are recorded.
- At least 8 of 10 samples have an average score of 4 or higher for relevance, readability, coherence, and task fulfilment.
- No sample contains gibberish or severe repetition that makes it unusable.
- No critical grounding failure occurs on source-based tasks.
- No unresolved critical failure is recorded. Any reviewer disagreement about a critical failure must be resolved and documented before acceptance.
- The model card and release notes describe the exact tested scope and limitations; passing this protocol does not establish broad reasoning, general factuality, or ChatGPT-level capability.

If a checkpoint fails, do not average away the failure. Keep the review record, change one or more documented training variables, retrain, and repeat the same evaluation suite. Compare checkpoints only when their corpus and evaluation conditions are recorded.

## Review record

Copy `experiments/human-review-template.json` for each candidate. Reviewers should enter scores and evidence independently before a release owner records the decision. Never pre-fill scores or mark a candidate as passed automatically.

## Current status

The previously inspected byte-token baseline did not meet this protocol: its generated samples were mostly incoherent despite passing the earlier automated degeneracy checks. It is not approved as a user-facing chatbot model. A future candidate must be trained and reviewed again.
