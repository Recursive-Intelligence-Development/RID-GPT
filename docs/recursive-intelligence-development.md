# Recursive Intelligence Development (RID) training method

## Meaning

RID stands for **Recursive Intelligence Development**. Here, recursion is not a synonym for repeating training or adding corrections. It is a rule for how capabilities are built.

A capability is never treated as an isolated subject label. It is represented as a node in a dependency graph. A higher capability is trained through a recursively expanded sequence of its prerequisite capabilities, followed by its own verified examples. As the graph grows deeper, the training material includes increasingly nested compositions.

The proposed method is called **Recursive Capability Weaving (RCW)**. RCW is the training procedure that gives the RID name its operational meaning.

## The defining mechanism

For a capability node C:

1. Identify the capabilities that C depends on.
2. Recursively expand each dependency until reaching foundational capabilities.
3. Assemble the verified demonstrations in dependency order.
4. Append C's own verified examples as the final stage.
5. Train on the resulting composed record, not only on isolated examples for C.
6. Increase the graph depth only when the prerequisite evidence and dataset are ready.
7. Evaluate both component skills and the composed capability on held-out tasks.

This is different from a simple correction loop. The main training unit is a **recursive capability weave**: an ordered composition of evidence-backed demonstrations for a target capability and its prerequisite closure.

For example:

- Arithmetic is a foundation.
- Fractions depend on arithmetic.
- Algebra depends on arithmetic and fractions.
- A later capability such as proportional reasoning may depend on fractions and algebra.

The algebra weave contains prerequisite demonstrations for arithmetic and fractions, then algebra demonstrations. The goal is to train the model on how the stages relate, rather than exposing it to disconnected topic examples.

## Why this is a distinct RID proposal

The novelty claim is deliberately narrow: RCW specifies a graph-defined, recursively expanded training unit as the primary curriculum construction mechanism. It is not claiming that prerequisite graphs, curriculum learning, compositional generalisation, or iterative training are individually new. Those are established areas. The RID proposal is their particular operational combination around recursive dependency closure and staged demonstration weaving.

This method is a research hypothesis until controlled experiments show that it improves compositional transfer compared with matched baselines.

## Capability graph format

Create a JSON file like this:

~~~json
{
  "format": "rid-gpt-capability-graph-v1",
  "capabilities": [
    {
      "id": "arithmetic",
      "name": "Arithmetic",
      "depends_on": [],
      "examples": [
        {
          "prompt": "What is 2 + 3?",
          "target": "5",
          "evidence": "Direct addition."
        }
      ]
    },
    {
      "id": "fractions",
      "name": "Fractions",
      "depends_on": ["arithmetic"],
      "examples": [
        {
          "prompt": "Simplify 6/8.",
          "target": "3/4",
          "evidence": "Divide numerator and denominator by 2."
        }
      ]
    },
    {
      "id": "algebra",
      "name": "Algebra",
      "depends_on": ["arithmetic", "fractions"],
      "examples": [
        {
          "prompt": "Solve x/2 = 3.",
          "target": "x = 6",
          "evidence": "Multiply both sides by 2."
        }
      ]
    }
  ]
}
~~~

Each example must contain a verified prompt, target and evidence. The graph compiler does not ask the model to invent targets and then trust them. It validates graph structure, rejects missing dependencies and cycles, computes dependency depth, and emits deterministic staged compositions.

## CLI

Install the current RID-GPT package and its development extras:

~~~bash
python -m pip install --upgrade "ridpy>=3.2.0,<4" "rid-gpt[dev]"
~~~

From a RID-GPT source checkout, run one baseline cycle:

~~~bash
rid-gpt-rid \
  --capability-graph experiments/capability-graph.json \
  --base-corpus data/base-corpus.txt \
  --depth 2 \
  --prompts experiments/held-out-prompts.json \
  --output-dir artifacts/rid-round-001 \
  --round 1 --seed 101 --steps 10000 --max-minutes 80
~~~

The CLI writes:
- `rid-recursive-weave-corpus.txt`: base material plus recursively composed capability records.
- `rid-recursive-weave-manifest.json`: graph, corpus and record hashes, dependency order, depth and lineage.
- `cycle/`: checkpointed training output, held-out evaluations and review template from the existing cycle runner.

For a later round, add new verified capability nodes or increase `--depth`, and provide the accepted parent checkpoint and completed review using the existing runner's `--parent-checkpoint` and `--parent-review` options. Keep the held-out prompt suite separate from all training data.

## How the method may achieve improvement

RCW is intended to improve:
- **Prerequisite reuse:** a higher-level training record repeatedly places prerequisite demonstrations in the context of a more complex task.
- **Compositional exposure:** the model sees related skills as ordered parts of one solution rather than only as independent topics.
- **Traceable curriculum growth:** each capability declares its prerequisites, evidence and depth.
- **Controlled expansion:** depth can be increased gradually rather than mixing every subject at once.
- **Auditable experiments:** graph and corpus hashes make each run reproducible.

The training objective in the current RID-GPT model remains next-token prediction. RCW changes the curriculum structure; it does not magically add a symbolic reasoning engine, prove skill acquisition, or guarantee transfer.

## Advantages

- Makes the recursive idea concrete in the training data itself.
- Exposes the model to dependency chains and combinations of earlier skills.
- Makes prerequisite assumptions explicit and testable.
- Allows training depth and graph structure to be varied experimentally.
- Keeps the training process auditable and reproducible.
- Can be applied across mathematics, logic, language, science and programming by defining subject-specific capability graphs.

## Disadvantages and risks

- **Graph design cost:** a poor dependency graph can teach the wrong order or omit essential prerequisites.
- **Data cost:** each node needs high-quality, independently checked examples and evidence.
- **Sequence-length pressure:** large prerequisite closures can create long records that exceed the model context window; the current compiler does not yet optimise or chunk long weaves.
- **Repeated-material bias:** prerequisites may be overrepresented, causing memorisation or imbalance.
- **False sense of reasoning:** next-token training on staged text does not prove that the model internally performs the stated steps.
- **Evaluation difficulty:** isolated accuracy is insufficient; tests must measure transfer to new combinations not present in training.
- **Small-model limits:** the current byte-level RID-GPT baseline may not have enough parameters, context or data to benefit fully.
- **No automatic truth discovery:** human experts or deterministic domain validators must supply and check targets.

## Experiments needed to validate it

Do not claim RCW works merely because the CLI runs or training loss falls. Compare at least three matched conditions:

1. **Flat baseline:** the same examples without recursive weaving.
2. **Prerequisite replay control:** the same total training bytes and examples, but without staged compositions.
3. **RCW:** recursively expanded, dependency-ordered weaves.

Hold architecture, tokenizer, training steps, data source, seed policy and evaluation suite constant. Use multiple seeds. Measure:
- held-out performance on each prerequisite skill;
- held-out performance on unseen combinations of prerequisite skills;
- transfer to deeper capability nodes;
- retention of earlier skills;
- output correctness and explanation validity, reviewed by independent evaluators;
- training tokens, wall time and memory.

The most important result is not a lower training loss. It is a statistically repeatable gain on unseen compositional tasks over both controls, without unacceptable loss on prerequisite skills.

## Current status and boundaries

The graph compiler and CLI are an implementation proposal until the updated test matrix passes. A passing software test verifies the compiler and runner, not model intelligence. RID-GPT remains separate from the official RID repository and consumes RIDPy as its runtime dependency.
