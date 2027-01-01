# Recursive capability-development training

## RID's training aim

RID means **Recursive Intelligence Development**. In the training context, the aim is to improve a model through successive, evidence-led development cycles. A cycle must measure current capability, locate weaknesses, create verified corrective material, train a successor, and test for both improvement and regression.

This is not a claim that a model can independently make itself more intelligent, verify all of its own outputs, or rewrite its own safeguards. The recursive process is a controlled engineering workflow.

## The cycle

1. **Establish a baseline.** Record the starting checkpoint, training corpus and source manifest, software revision, model configuration, seed, and fixed held-out prompt set.
2. **Train on a documented curriculum.** Combine approved source material, worked examples, and instruction/answer pairs. Record source rights and provenance.
3. **Probe capability.** Run the same held-out tests each round, plus a separate set of newly authored diagnostic prompts. Save every output; do not cherry-pick.
4. **Diagnose weaknesses.** Group errors by skill and failure type: missing knowledge, incorrect procedure, invalid inference, failure to follow instructions, incoherence, repetition, or unsupported claims.
5. **Create corrective examples.** Humans or deterministic domain validators must check each target answer and attach evidence. Raw model-generated answers are proposals, never training truth by default.
6. **Build the next curriculum.** Keep the stable base corpus as replay material, add the approved corrections, deduplicate where appropriate, and record the exact mixture and hashes.
7. **Train a successor.** Initialize from the last accepted checkpoint's weights. When the corpus changes, reset the optimizer state and record the parent checkpoint hash; do not pretend this is an exact resume. Within one unchanged corpus, normal resumable chunks retain Adam state.
8. **Evaluate and gate.** Run the fixed benchmark and a diagnostic set. Two independent reviewers score generated samples. Accept only if targeted performance improves and no critical regression or failure remains; otherwise retain the previous accepted checkpoint and revise the next cycle.

## Why a recursive cycle rather than repeatedly increasing steps?

More steps on the same corpus can reduce next-token training loss without fixing a specific capability weakness. A recursive cycle changes the learning distribution based on measured errors while preserving earlier material for rehearsal. It separates exact resume (same corpus and settings) from warm-starting a successor on changed data.

## Run one cycle

Prepare:
- A UTF-8 base corpus built from licensed documents, explanations, worked examples, or an existing subject corpus.
- A versioned JSON file of held-out prompts. These prompts must not appear in the training corpus or corrective examples.
- Optionally, a JSON file of approved corrections from the previous round.

Example first round:

~~~bash
rid-gpt-recursive-cycle \
  --base-corpus data/base-corpus.txt \
  --prompts experiments/held-out-prompts.json \
  --output-dir artifacts/recursive/round-001 \
  --round 1 --seed 101 --max-minutes 95 --steps 10000
~~~

The cycle creates a deterministic mixed corpus and manifest, trains in checkpointed chunks, evaluates the held-out prompts, and writes a two-reviewer template. It ends with the candidate marked **awaiting independent human review**; it never promotes a checkpoint automatically.

Prompt files can be a list of strings for a first-round baseline; those are treated as general anchor prompts. For recursive parent/candidate comparisons, use objects with an ID, topic, prompt and track. Include both targeted prompts for the capability being improved and stable anchor prompts for skills that must not regress:

~~~json
{
  "prompts": [
    {"id": "math-target-01", "topic": "fractions", "track": "targeted", "prompt": "Simplify 6/8 and explain the steps."},
    {"id": "language-anchor-01", "topic": "language", "track": "anchor", "prompt": "Summarise this supplied paragraph in one sentence: ..."}
  ]
}
~~~

Use at least 10 prompts. The same fixed suite should be reused across rounds; add fresh diagnostic prompts in a separate file and never train on the held-out suite.

## Review and run the next cycle

1. Two reviewers independently fill every score in human-review.json. Score relevance, readability, coherence and task fulfilment from 1 to 5; mark critical failures.
2. Set decision to **accept** only when at least 80% of samples average 4 or higher across those dimensions, there are no critical failures, targeted-skill scores improve by at least 0.25 average points over the parent, and anchor scores do not regress by more than 0.5 points.
3. Create corrections-for-next-round.json with only verified examples:

~~~json
{
  "format": "rid-gpt-recursive-corrections-v1",
  "corrections": [
    {
      "id": "math-001",
      "topic": "fractions",
      "prompt": "Simplify 6/8.",
      "target": "6/8 simplifies to 3/4 after dividing numerator and denominator by 2.",
      "evidence": "The numerator and denominator share the common factor 2.",
      "reviewed_by": "reviewer-a",
      "approved": true
    }
  ]
}
~~~

4. Start round 2 from the accepted round 1 checkpoint, and provide its completed review record:

~~~bash
rid-gpt-recursive-cycle \
  --base-corpus data/base-corpus.txt \
  --prompts experiments/held-out-prompts.json \
  --corrections artifacts/recursive/round-001/corrections-for-next-round.json \
  --parent-checkpoint artifacts/recursive/round-001/rid-gpt-recursive-round-001.json \
  --parent-review artifacts/recursive/round-001/human-review.json \
  --output-dir artifacts/recursive/round-002 \
  --round 2 --seed 102 --max-minutes 95 --steps 10000
~~~

The runner verifies the parent checkpoint hash in the review record, requires two distinct reviewers and scores for every sample, checks improvement on targeted prompts and retention on anchor prompts, and refuses to warm-start from a review that fails the acceptance threshold. It also rejects corrective examples that duplicate a fixed held-out prompt.

## What is and is not automatic

The runner automates deterministic corpus assembly, checkpoint lineage, warm-start training, held-out generation, hashing, and review-gate validation. It does not invent authoritative answers, decide that its own generated output is correct, or promote a candidate without completed review evidence. Human reviewers and deterministic subject-specific tests supply the correction signal.

## Initial experimental settings

Start with a small pilot: one subject, a documented base corpus, 20–50 fixed held-out questions, 100–300 approved corrective examples if available, and a modest training budget. Use the same evaluation prompts across rounds. Change one major variable at a time. Compare checkpoints on both target skills and stable anchor skills.

An initial experiment can aim for 70–80% of training bytes from stable replay material and 20–30% from targeted corrections, but this is not a universal optimum. The corpus manifest records the estimated correction-byte share; adjust --correction-repeats and inspect that measured value rather than assuming a fixed ratio. A byte-level language model and small Transformer may remain limited by architecture, data scale, and context length; recursive training does not remove those limits.

## Research context

This workflow combines and adapts established ideas rather than claiming the general concept of iterative improvement is new. Related approaches include [STaR](https://proceedings.neurips.cc/paper_files/paper/2022/hash/639a9a172c044fbb64175b5fad42e9a5-Abstract-Conference.html), [Self-Refine](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html), and [Self-Rewarding Language Models](https://proceedings.mlr.press/v235/yuan24d.html). RID-GPT's contribution to test is the explicit combination of weakness-directed, evidence-backed corrections, stable replay, checkpoint lineage, paired parent/candidate review, and gated successor adoption.
