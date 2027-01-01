# RCW Weaving Pilot — preregistered experiment

**Status:** protocol draft; no training result exists yet  
**Repository:** RID-GPT (model-specific experiment only)  
**Question:** Does local, dependency-ordered prerequisite weaving improve transfer to unseen algebra problems beyond random ordering or a global easy-to-hard curriculum?

## Hypothesis

For a fixed multiset of verified arithmetic, fraction and algebra demonstrations, arranging each algebra target after its relevant arithmetic and fraction demonstrations (RCW weaving) will improve held-out performance on algebra problems that combine those prerequisite skills, without materially reducing prerequisite-skill retention.

This is a hypothesis, not an established property of RCW.

## Scope

One small subject: arithmetic → fraction operations → simple linear equations with fractional expressions. No autonomous agents, persistent memory, retrieval system, self-generated labels, or multi-generation evolution are included in this pilot.

## Dataset construction

Create deterministic, human-checkable training and held-out examples from disjoint parameter sets. Each record contains a prompt, worked target, capability label, and a short correctness rationale. Training examples must not share exact equations or parameter tuples with held-out examples. The held-out suite is fixed before training and is never included in any training corpus.

Build a multiset of atomic demonstration blocks. For every algebra target, assign one arithmetic prerequisite demonstration and one fraction prerequisite demonstration. The three experimental corpora contain exactly the same blocks with the same multiplicities and separators; only block order changes:

1. **Random-order control:** deterministic seeded permutation of all blocks.
2. **Easy-to-hard control:** all arithmetic blocks, then all fraction blocks, then all algebra target blocks.
3. **RCW weave:** for each algebra target, place its assigned arithmetic demonstration, then its fraction demonstration, then that algebra target.

This controls total example exposure and corpus size. Record SHA-256 hashes, byte/token counts, block IDs, ordering seed and the generated corpus for every arm. Confirm the three corpora have identical block multisets and identical UTF-8 byte counts before training. Because RID-GPT uses a byte tokenizer, UTF-8 byte counts are also token counts.

## Training controls

Use the same RID-GPT architecture, tokenizer, initial parameter seed, optimizer, learning rate, batch size, context length, training-token budget, evaluation schedule and software revision for all arms. Use at least three paired seeds. Each seed starts all three arms from the same initial model weights. Do not tune one arm independently. Record all settings and checkpoint hashes.

If the implementation samples random contiguous windows, keep the sampling algorithm and number of sampled tokens identical across arms. Do not use different numbers of optimizer steps as a substitute for a matched token budget.

## Evaluation

Evaluate each checkpoint on the same hidden, held-out problems:

- arithmetic prerequisite accuracy;
- fraction prerequisite accuracy;
- algebra accuracy;
- unseen algebra combinations requiring both prerequisite skills;
- exact numeric answer correctness on each capability. The first pilot does not score explanation quality; that requires a separate blinded review stage.

Use deterministic answer checking. The current runner extracts the first numeric answer from each completion, so inspect raw samples for formatting failures and do not interpret this metric as proof of valid reasoning. Report each seed separately, mean and dispersion, and paired differences between arms. Also report training loss, wall time and memory, but do not treat lower training loss as proof of capability.

## Primary outcome and decision rule

**Primary outcome:** held-out accuracy on unseen algebra combinations.

RCW earns a provisional positive result only if it beats both controls on the primary outcome across paired seeds, with a positive mean paired difference and no material decline in arithmetic or fraction retention. Report uncertainty; do not claim statistical significance from three seeds alone. If the result is mixed or indistinguishable, expand seeds or revise the mechanism rather than declare success.

## Integrity and exclusions

- No held-out prompt or answer may enter training data.
- No model-generated answer becomes a target without independent verification.
- No corpus may differ in block multiplicity or token budget across arms.
- Preserve raw generations, scoring records, logs, configs, hashes and checkpoints.
- Report failures and negative results.
- Software tests establish implementation correctness, not intelligence improvement.

## Pilot commands

From the RID-GPT repository root, generate the three matched corpora and the separate held-out suite:

```bash
python scripts/build_rcw_pilot.py --output-dir artifacts/rcw-pilot-data
```

After the data builder and runner pass CI, run the paired-seed pilot:

```bash
python scripts/run_rcw_pilot.py \
  --data-dir artifacts/rcw-pilot-data \
  --output-dir artifacts/rcw-pilot-results \
  --seeds 17,29,41 --steps 50
```

The runner uses identical model settings and token budgets for each arm and seed. It saves checkpoints containing model parameters and Adam optimizer moments, per-run reports, generated samples and a summary. The runner does not yet implement automatic resume. Its automated score checks the first numeric answer only; it does not establish that the reasoning is valid. Explanation review remains a separate step.

## Next implementation steps

1. Qualify the deterministic dataset generator and disjoint held-out set.
2. Qualify the three matched orderings and verify identical block multisets and token counts.
3. Qualify the paired-seed runner, checkpointing and machine-readable reports.
4. Test the harness on a tiny smoke run before spending the full pilot budget.
5. Run the preregistered experiment only after data and harness audits pass.

**Boundary:** this pilot lives in RID-GPT. Generic RCW implementation may later move into RIDPy after the core mechanism is supported by evidence; no RID-GPT-specific model code belongs in the official RID repository.
